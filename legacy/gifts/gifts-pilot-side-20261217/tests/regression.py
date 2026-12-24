"""Fast checks of the public RGB path and control logic, with no hardware or renderer."""

import sys
import unittest
from pathlib import Path
from dataclasses import replace
from copy import deepcopy
from unittest.mock import patch, Mock
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from arm import HOME, fast, ik, center
from geometry import rect, rig
from perception import Vision, Observation, Gift, Goal, color_ring
from packing import grips, source_grips, opposing_faces, hand_space, ring_options
from collision import hit_tree, swept_tree, neighbours, payload_reason
from world import World, partial
from look import viewpoint
from plan import Planner
from pilot import Pilot, Executor
from recovery import retreat
from station import folder_observation, FIXTURES, obstacles, session
from stand.schedule import compile_move, statistics
from stand.sensors import stationary_exposure


def package(xy=(0.0, 0.0), size=(0.105, 0.072), z=0.040, uid=0):
    xy = np.asarray(xy, float)
    size = np.asarray(size, float)
    return Gift(xy, rect(xy, size, 0.0), z, 0.0, size, "box", 0.75, 3, uid)


def feedback(q=HOME, w=0.085, t=0.0, speed=0.0):
    return dict(
        q=q.copy(),
        dq=np.full(6, speed),
        gripper_width=w,
        time=t,
        motion_blocked=False,
        images={},
        image_age=0.1,
    )


class WristCorrection(unittest.TestCase):
    def test_only_distinct_fresh_exposures(self):
        from stand.wrist import capture
        clock = [8.0]
        def pause(seconds):
            clock[0] += seconds
        cameras = Mock()
        cameras.bundle.side_effect = [
            ({"wrist": t}, {"wrist": t}) for t in (7.5, 8.005, 8.005, 8.033)
        ]
        frames, stamps = capture(cameras, 8.0, lambda: clock[0], pause)
        self.assertEqual(frames, [8.005, 8.033])
        self.assertEqual(frames, stamps)

    def test_wrist_in_table_coordinates_and_disagreement(self):
        import cv2 as cv
        from stand.wrist import measure, Uncertain
        from geometry import circles
        from arm import pose
        q = ik(pose([-0.10, -0.15], 0.19, -0.25, 0.13), HOME)
        cam = rig(q)["wrist"]
        xy = np.array([-0.10, -0.15])
        size = np.array([0.113, 0.078])
        obj = replace(package(xy, size, 0.034), yaw=-0.25, poly=rect(xy, size, -0.25))
        def render(points):
            img = np.full((720, 1280, 3), 165, np.uint8)
            uv = cam.project(points, 0.034)
            cv.fillPoly(img, [np.rint(uv).astype(np.int32)], (15, 20, 45))
            return img
        delta = np.array([-0.007, 0.005])
        grip = SimpleNamespace(yaw=-0.25)
        image = render(obj.poly + delta)
        result = measure(obj, grip, q, [image, image])
        np.testing.assert_allclose(result.xy, xy + delta, atol=0.0015)
        np.testing.assert_allclose(result.size, size, atol=0.002)
        with self.assertRaises(Uncertain):
            measure(obj, grip, q, [image, render(obj.poly)])
        with self.assertRaises(Uncertain):
            measure(obj, grip, q, [image, np.zeros_like(image)])
        circle = replace(obj, kind="round", poly=circles(xy, 0.045), size=np.array([0.09, 0.09]))
        image = render(circle.poly + delta)
        result = measure(circle, grip, q, [image, image])
        np.testing.assert_allclose(result.xy, xy + delta, atol=0.002)
        self.assertEqual(result.kind, "round")

    def test_correction_preserves_drop_and_axis(self):
        from arm import Way, axis_angle, pose
        from stand.wrist import translate
        obj = package([-0.11, -0.16])
        steps = [Way(k, ik(pose(obj.xy, z, 0.1, 0.09), HOME), 0.09, 0.09)
                 for k, z in zip(("above", "approach", "pick", "grip", "lift", "carry", "place"),
                                 (0.19, 0.085, 0.041, 0.041, 0.19, 0.19, 0.041))]
        from plan import Plan
        original = Plan(obj, grips(obj)[0], None, steps, np.array([0.2, 0.0]))
        delta = np.array([0.008, -0.003])
        new = translate(original, replace(obj, xy=obj.xy + delta, poly=obj.poly + delta))
        self.assertIs(new.grip, original.grip)
        self.assertIs(new.expected, original.expected)
        for before, after in zip(steps[:5], new.steps[:5]):
            np.testing.assert_allclose(center(after.q, 0.09) - center(before.q, 0.09),
                                       np.r_[delta, 0], atol=0.00002)
            self.assertAlmostEqual(axis_angle(before.q), axis_angle(after.q), places=4)
        for before, after in zip(steps[5:], new.steps[5:]):
            self.assertIs(before, after)


class VariableScene(unittest.TestCase):
    def setUp(self):
        self.goal = Goal("ring", np.zeros(2))
        self.cubes = [
            package((x, y), (0.030, 0.030), 0.030)
            for x in (0.32, 0.36, 0.40, 0.44, 0.48, 0.52)
            for y in (-0.14, 0.14)
        ]

    def test_tracks_follow_observations_instead_of_a_quota(self):
        for count in (1, 5, 7, 10, 12):
            w = World()
            items = self.cubes[:count]
            w.update(Observation(deepcopy(items), self.goal))
            w.update(Observation(deepcopy(items[::-1]), self.goal))
            self.assertEqual(len(w.objects), count)
            self.assertEqual(len({o.uid for o in w.objects}), count)
            self.assertFalse(w.packed)

    def test_late_cubes_and_occlusion(self):
        w = World()
        for indices in (range(7), range(1, 10), range(10), range(2), range(10)):
            w.update(Observation([deepcopy(self.cubes[i]) for i in indices], self.goal))
        self.assertEqual(len(w.objects), 10)
        self.assertEqual(len(w.hidden), 0)
        for obj in w.objects:
            np.testing.assert_allclose(obj.xy, self.cubes[obj.uid].xy)

    def test_done_with_any_nonempty_set_and_no_outstanding_tracks(self):
        w = World()
        w.update(Observation([], self.goal))
        self.assertFalse(w.packed)
        packed = [package((x * 0.04, y * 0.04), (0.03, 0.03)) for x in range(-2, 3) for y in (-1, 1)]
        for count in (1, 5, 7, 10):
            w.update(Observation(deepcopy(packed[:count]), self.goal))
            self.assertTrue(w.packed)
            self.assertEqual(len(w.bases), count)
        w.update(Observation(deepcopy([*packed, *self.cubes[:3]]), self.goal))
        w.update(Observation(deepcopy(packed), self.goal))
        self.assertFalse(w.packed)
        self.assertEqual(len(w.active), 3)

    def test_close_cubes_and_duplicate_views(self):
        from perception import consensus, shape

        candidates = []
        for width in (0.020, 0.030, 0.035):
            center = np.array([0.0, len(candidates) * 0.020])
            lid = shape(rect(center, [width, width], 0.1), width, 0.80, 2)
            self.assertIsNotNone(lid)
            candidates.extend((k, deepcopy(lid)) for k in ("left", "right"))
        self.assertEqual(len(consensus(candidates)), 3)

    def test_partial_lid_at_different_support_heights(self):
        import cv2 as cv
        from perception import match_lid

        cameras = rig(HOME)
        left, right = cameras["left"], cameras["right"]
        frame = rect(left.wh / 2 - 0.5, left.wh, 0).astype("f")
        for z in (0.030, 0.078):
            # Move the projected centre to the image boundary in both trials.
            xy = left.xy([[675, left.wh[1] - 1]], z)[0]
            lid = rect(xy, [0.032, 0.028], 0.30)
            _, clipped = cv.intersectConvexConvex(left.project(lid, z).astype("f"), frame)
            source = right.project(lid, z).astype("f")
            levels = np.arange(0.018, 0.142, 0.002)
            o = match_lid([source], right, cameras, {"left": [clipped]}, levels)
            self.assertIsNotNone(o)
            self.assertLess(abs(o.height - z), 0.0021)
            np.testing.assert_allclose(o.xy, xy, atol=0.004)
            self.assertIsNone(match_lid([source], right, cameras, {"left": []}, levels))

    def test_recover_fragment_only_with_independent_edges(self):
        from stand.edges import fit_frame
        from geometry import rot

        cameras = rig(HOME)
        center = np.array([0.11, 0.045])
        for angle in (-0.63, 0.13):
            lid = rect(center, [0.18, 0.085], angle)
            lines = {}
            for name in ("left", "right"):
                c = cameras[name]
                corners = c.xy(c.project(lid, 0.06), 0.0)
                lines[name] = np.stack([corners, np.roll(corners, -1, axis=0)], axis=1)
            xy = center + rot(angle) @ [0.035, 0.005]
            part = replace(package(xy, [0.07, 0.06], 0.052), kind="contour")
            fitted = fit_frame(part, cameras, lines, [part])
            self.assertEqual(fitted.kind, "box")
            np.testing.assert_allclose(fitted.xy, center, atol=0.003)
            np.testing.assert_allclose(fitted.size, [0.18, 0.085], atol=0.003)
            self.assertIs(fit_frame(part, cameras, {"left": lines["left"]}, [part]), part)
            other = package(center - rot(angle) @ [0.05, 0.0], [0.03, 0.03])
            self.assertIs(fit_frame(part, cameras, lines, [part, other]), part)

    def projected_sides(self, cameras, poly, height):
        output = {}
        for k, cam in cameras.items():
            xy = cam.xy(cam.project(poly, height), 0)
            output[k] = np.stack((xy, np.roll(xy, -1, axis=0)), axis=1)
        return output

    def test_three_views_recover_label_with_distracting_stripes(self):
        from stand.edges import fit_frame
        from geometry import rot
        cameras = rig(HOME)
        xy = np.array([0.16, -0.07])
        for a in (-0.53, 0.38):
            lid = rect(xy, [0.19, 0.098], a)
            lines = self.projected_sides(cameras, lid, 0.068)
            part = package(xy + rot(a) @ [0.05, 0.0], [0.055, 0.044], 0.064)
            stripes = np.array([xy + [[x, -0.09], [x, 0.09]] for x in np.linspace(-0.02, 0.02, 40)])
            lines["wrist"] = stripes
            fitted = fit_frame(part, cameras, lines, [part])
            self.assertEqual(set(fitted.edge_views), set(cameras) - {"wrist"})
            np.testing.assert_allclose(fitted.xy, xy, atol=0.003)
            np.testing.assert_allclose(fitted.size, [0.19, 0.098], atol=0.003)
            self.assertTrue(all(g.width > 0.09 and not g.recess for g in grips(fitted)))
            self.assertTrue(grips(fitted))
            lines["right"] = np.empty((0, 2, 2))
            # Repeated detections on one camera cannot turn two votes into three.
            lines["left"] = np.tile(lines["left"], (6, 1, 1))
            self.assertIs(fit_frame(part, cameras, lines, [part]), part)

    def test_two_printed_halves_vs_neighbouring_boxes(self):
        from stand.edges import fit_frame
        cameras = rig(HOME)
        center = np.array([0.08, 0.05])
        halves = [package(center + [x, 0], [0.07, 0.072], 0.04) for x in (-0.04, 0.04)]
        lines = self.projected_sides(cameras, rect(center, [0.16, 0.08], 0), 0.04)
        fitted = fit_frame(halves[0], cameras, lines, halves)
        np.testing.assert_allclose(fitted.size, [0.16, 0.08], atol=0.003)
        # A visible dividing edge is inconsistent with one unbroken lid.
        for k, cam in cameras.items():
            seam = cam.xy(cam.project(center + [[0, -0.04], [0, 0.04]], 0.04), 0)
            lines[k] = np.concatenate((lines[k], seam[None]))
        for half in halves:
            separate = fit_frame(half, cameras, lines, halves)
            np.testing.assert_allclose(separate.xy, half.xy, atol=0.003)
            np.testing.assert_allclose(separate.size, [0.08, 0.08], atol=0.003)

    def test_stereo_alias_needs_two_distinct_owners_and_a_contradiction(self):
        from stand.edges import remove_ghosts
        cams = rig(HOME)
        false = replace(package([0.1, -0.1], [0.05, 0.04], 0.12), views=2)
        owners = [
            package(cam.xy(cam.project(false.xy[None], 0.12), 0.04)[0], [0.09, 0.08])
            for cam in (cams["left"], cams["right"])
        ]
        info = dict(cams=cams, maps=dict.fromkeys(cams))
        values = dict(left=0.95, right=0.87, shoulder_down=0.1)
        with patch("perception.lid_support", return_value=values):
            self.assertEqual(len(remove_ghosts(owners + [false], info)), 2)
            values["shoulder_down"] = 0.93
            self.assertEqual(len(remove_ghosts(owners + [false], info)), 3)

    def test_invalid_telemetry_does_not_position_moving_cameras(self):
        from tempfile import TemporaryDirectory
        import json

        with TemporaryDirectory() as path:
            dst = Path(path)
            qs = {}
            for f in (FIXTURES / "ring").glob("*.jpg"):
                (dst / f.name).write_bytes(f.read_bytes())
                qs[f.stem] = [0] * 6
            (dst / "frame.json").write_text(json.dumps(dict(q=[0] * 6, q_image=qs)))
            images, _, valid = folder_observation(dst)
            self.assertEqual(set(images), {"left", "right"})
            self.assertFalse(valid)


class Controller(unittest.TestCase):
    def test_retry_diversifies_contacts_on_a_low_platform(self):
        from insert import tight_approaches
        from packing import Drop, Grip

        def option(g, score, h):
            return (score, g, 1, 0, 0, 0, Drop(np.zeros(2), 0, h))

        centre = Grip(0.0, 0.085, np.zeros(2), 0.085)
        outward = Grip(0.0, 0.085, np.array([0.0, -0.009]), 0.013)
        choices = [
            option(centre, 4, 0.055),
            option(centre, 3, 0.040),
            option(outward, 2, 0.045),
            option(outward, 1, 0.037),
        ]
        ordered = tight_approaches(choices)
        self.assertIs(ordered[0], choices[3])
        self.assertIs(ordered[1], choices[1])
        self.assertEqual({id(v) for v in choices}, {id(v) for v in ordered})

    def test_activation_is_explicit_and_cannot_reset_a_fault(self):
        from stand.actor import Actor, GripperFault

        actor = Actor.__new__(Actor)
        actor.log = Mock()
        actor.robot = Mock()
        actor.api = Mock()
        actor.position = Mock(return_value=HOME)
        cold = dict(ACT=0, STA=0, FLT=0, GTO=0, COU=0, OBJ=0, POS=0, PRE=0)
        ready = dict(cold, ACT=1, STA=3)
        actor.read = Mock(return_value=cold)
        with self.assertRaises(GripperFault):
            actor.start()
        actor.read.return_value = dict(cold, FLT=10)
        with self.assertRaises(GripperFault):
            actor.start(activate=True)
        activate = actor.api.grip.interface.activate
        activate.assert_not_called()
        actor.read.side_effect = [cold, ready, ready]
        actor.start(activate=True)
        actor.start(activate=True)
        activate.assert_called_once_with(actor.robot, HOME)

    def test_settings_reread_never_duplicates_requested_motion(self):
        from stand.fingers import Fingers

        interface = SimpleNamespace(
            SPEED=12,
            sample_state=None,
            read_lines=lambda: [],
            socket_script=lambda lines: "\n".join(lines),
        )
        fingers = Fingers(interface)
        for close, previous, release in [(50, 76, True), (95, 53, False)]:
            body = fingers.program(close, previous, release=release)
            self.assertEqual(body.count('socket_set_var("POS",'), 1)
            self.assertEqual(body.count('socket_set_var("SPE",'), 1)
            self.assertEqual(body.count('socket_get_var("SPE",'), 2)
            self.assertEqual(body.count('socket_get_var("FOR",'), 2)
            self.assertIn('textmsg("@_FAIL_SETTINGS")', body)
            self.assertLess(body.index("if configured:"), body.index('socket_set_var("POS",'))
            self.assertLess(body.index("if not configured:"), body.index("if configured:"))
            self.assertGreaterEqual(body.count('socket_get_var("FLT","bb")==0'), 2)

    def test_rtde_reader_handles_every_split_in_a_record(self):
        from io import BytesIO
        from rtde_twin import SAMPLE, read_record

        x = SAMPLE.pack(*range(13))
        y = SAMPLE.pack(*range(13, 26))
        for n in range(len(x)):
            f = BytesIO(x + y[:n])
            np.testing.assert_array_equal(read_record(f), np.arange(13))
            self.assertIsNone(read_record(f))
            self.assertEqual(f.tell(), len(x))
            f.seek(0, 2)
            f.write(y[n:])
            f.seek(len(x))
            np.testing.assert_array_equal(read_record(f), np.arange(13, 26))
            self.assertIsNone(read_record(f))

    def test_rtde_interpolation_tracks_quadratic_motion(self):
        from rtde_twin import interpolate

        def state(t):
            return np.r_[t, np.ones(6) * (t * t + t), np.ones(6) * (2 * t + 1)]

        for t in (1.02, 1.028, 1.036, 1.04):
            np.testing.assert_allclose(
                interpolate(state(1.02), state(1.04), t), state(t)[1:7], atol=1e-12
            )


class Geometry(unittest.TestCase):
    def test_four_cameras_roundtrip(self):
        xy = np.array([[0.05, 0.05], [0.31, 0.12], [-0.42, -0.08]])
        cameras = rig(HOME)
        self.assertEqual(set(cameras), {"left", "right", "wrist", "shoulder_down"})
        for c in cameras.values():
            np.testing.assert_allclose(c.xy(c.project(xy, 0.06), 0.06), xy, atol=2e-5)

    def test_round_red_lid_is_not_a_table_marking(self):
        # A solid red region also has many points 195 mm from the centre.
        # Project a band and a solid disk through the same distorted optics.
        import cv2 as cv
        from geometry import circles

        cam = rig(HOME)["wrist"]
        xy = np.array([0.13, 0.0])
        im = np.zeros((*cam.wh[::-1], 3), np.uint8)

        def disk(radius, rgb):
            pixels = np.rint(cam.project(circles(xy, radius, 150), 0.002)).astype(np.int32)
            cv.fillConvexPoly(im, pixels, rgb)

        disk(0.20, (226, 38, 42))
        self.assertIsNone(color_ring(im, cam))
        disk(0.19, (0, 0, 0))
        fit = color_ring(im, cam)
        self.assertIsNotNone(fit)
        self.assertLess(np.linalg.norm(fit[0] - xy), 0.002)

    def test_wider_contact_keeps_a_verified_exit(self):
        from stand.actor import Actor
        import stand.actor as module

        actor = Actor.__new__(Actor)
        actor.arm = Mock()
        actor.log = Mock()
        actor.gaps = np.linspace(0.14, 0, 256)
        actor.opening = Mock(return_value="")
        previous = actor.register(0.096)
        with patch.object(module, "check_edge", return_value="") as check:
            index = actor.release_gap(HOME, [], 0.096, previous, None, ())
            self.assertGreater(actor.width(index) - 0.096, 0.012)
            check.assert_called_once()
            actor.opening.assert_called_once()
            self.assertEqual(actor.release_gap(HOME, [], 0.080, previous, None, ()), previous)
            check.assert_called_once()
            check.return_value = "blocked"
            self.assertEqual(actor.release_gap(HOME, [], 0.096, previous, None, ()), previous)

    def test_fragmented_crown_and_single_occluded_corner(self):
        # Three oblique/noisy views. The lit halves alone intersect ~8 cm
        # away from the tree. A diagonal through the missing box corner
        # can exceed the full opening on release even if the mask fits.
        ims, q, qs = folder_observation(FIXTURES / "partial")
        o = Vision(temporal=True).detect(ims, q, qs)
        self.assertEqual(set(o.names), {"right", "shoulder_down", "wrist"})
        self.assertEqual(o.goal.mode, "tree")
        self.assertLess(np.linalg.norm(o.goal.xy - [0.0423, -0.0491]), 0.006)
        self.assertIsNotNone(o.goal.profile)
        self.assertGreater(o.goal.canopy, 0.18)
        p = np.array([-0.433, 0.119])
        lid = min(o.gifts, key=lambda a: np.linalg.norm(a.xy - p))
        self.assertEqual(lid.kind, "box")
        self.assertLess(np.linalg.norm(lid.xy - p), 0.005)
        self.assertGreater(min(lid.size), 0.100)
        for g in grips(lid):
            self.assertLess(abs(np.sin(2 * (g.yaw - lid.yaw))), 0.03)

    def test_partial_rectangle_keeps_three_static_edges(self):
        # Recess of one edge, with the long axis now switched, is distinct
        # from a translated package. A fresh displacement overrides history.
        a = package([0.38, 0.08], (0.106, 0.104))
        b = package([0.387, 0.08], (0.104, 0.092))
        b.yaw = np.pi / 2
        b.poly = rect(b.xy, b.size, b.yaw)
        w = World()
        w.goal = Goal("tree", np.zeros(2))
        w.add(a)
        w.update(Observation([b], w.goal))
        self.assertIs(w.objects[0], a)
        self.assertNotIn(a.uid, w.hidden)
        c = package([0.397, 0.08], (0.106, 0.104))
        w.update(Observation([c], w.goal))
        self.assertIs(w.objects[0], c)
        w.displaced.add(c.uid)
        w.update(Observation([a], w.goal))
        self.assertIs(w.objects[0], a)

    def test_incomplete_tree_views_do_not_relocate_the_goal(self):
        from perception import tree
        from canopy import volume
        import cv2 as cv

        cams = rig(HOME)
        masks = {}
        for k in ("wrist", "left"):
            m = np.zeros(tuple(cams[k].wh[::-1]), np.uint8)
            cv.circle(m, tuple(cams[k].wh // 2), 171, 1, -1)
            masks[k] = {3: m}
            self.assertIsNone(tree(masks, cams))
        # Two isolated horizontal slices of common evidence cannot establish
        # an independent 3-D tree position.
        old = Goal("tree", np.array([-0.048, -0.064]))
        w = World()
        w.update(Observation([], old))
        few = np.zeros((75, 48))
        few[20:22] = 0.19
        artifact = Goal("tree", np.array([-0.221, -0.118]))
        with patch("canopy.reconstruct", return_value=few):
            g = volume(artifact, masks, cams)
        self.assertIsNone(g)
        w.update(Observation([], g))
        self.assertIs(w.goal, old)

    def test_unprinted_canopy_via_elevation(self):
        # A crown represented only by connected colour surfaces. All cameras
        # must agree on occupied space well above the tops of the packages.
        from geometry import circles
        from canopy import broad_foreground
        import cv2 as cv

        xy = np.array([-0.065, -0.045])
        cams = rig(HOME)
        images = {}
        for k, cam in cams.items():
            pts = np.concatenate(
                [
                    cam.project(circles(xy, r, 100), h)
                    for h, r in [(0.12, 0.187), (0.22, 0.17), (0.31, 0.11), (0.48, 0.069)]
                ]
            )
            region = cv.convexHull(np.rint(pts).astype(np.int32))
            im = np.full((*cam.wh[::-1], 3), 119, np.uint8)
            cv.fillConvexPoly(im, region, (34, 115, 73))
            images[k] = im
        goal, silhouettes = broad_foreground(images, cams)
        self.assertIsNotNone(goal)
        self.assertGreaterEqual(len(silhouettes), 3)
        self.assertLess(np.linalg.norm(goal.xy - xy), 0.008)
        self.assertLess(abs(goal.canopy - 0.187), 0.012)
        self.assertLess(abs(goal.clearance - 0.12), 0.012)
        # The side views can still establish the crown when another source
        # fails and the wrist camera points away from it.
        partial = {k: v.copy() for k, v in images.items() if k != "right"}
        partial["wrist"].fill(119)
        g, _ = broad_foreground(partial, cams)
        self.assertIsNotNone(g)
        self.assertLess(np.linalg.norm(g.xy - xy), 0.010)
        # A flat colored patch on the floor is not an elevated volume.
        for k, cam in cams.items():
            images[k].fill(119)
            pts = cam.project(circles(xy, 0.187, 100), 0.002)
            cv.fillConvexPoly(images[k], np.rint(pts).astype(np.int32), (34, 115, 73))
        self.assertIsNone(broad_foreground(images, cams)[0])

    def test_exposure(self):
        samples = [
            dict(received_s=1.0 + 0.002 * i, q=HOME + i * 0.0002, v=np.full(6, 0.1)) for i in range(20)
        ]
        out = stationary_exposure(samples, dict(wrist=1.013, left=0.15))
        self.assertNotIn("left", out)
        np.testing.assert_allclose(out["wrist"], HOME + 0.0013, atol=1e-8)

    def test_kinematics(self):
        q = HOME + np.array([0.143, 0.11, 0.15, -0.03, 0.15, -0.25])
        pose = fast(q)[0]
        solved = ik(pose, HOME)
        np.testing.assert_allclose(fast(solved)[0], pose, atol=3.5e-5)

    def test_rectangular_contact_uses_short_axis(self):
        o = package(size=(0.188, 0.076))
        gs = grips(o)
        self.assertGreater(len(gs), 0)
        self.assertTrue(all(abs(g.width - 0.076) < 0.0001 for g in gs))
        self.assertFalse(grips(package(size=(0.16, 0.15))))
        g = gs[0]
        self.assertFalse(hand_space(o.xy, g.yaw, g.width, g.extra, [package((0.0, 0.083))]))
        self.assertTrue(hand_space(o.xy, g.yaw, g.width, g.extra, [package((0.0, 0.123))]))

    def test_truncated_corner_does_not_lead_to_diagonal_wedge(self):
        from perception import shape

        # A partial lid contour from a three-camera, shifted exposure. The
        # triangle missing in the upper left is not a physical recess.
        mm = np.array(
            [
                [-29, 62],
                [-30, 59],
                [-15, 41],
                [-16, 37],
                [-12, 33],
                [-39, 27],
                [-54, 29],
                [-56, 22],
                [-52, 18],
                [-64, -22],
                [-60, -26],
                [-64, -42],
                [-56, -50],
                [-22, -54],
                [46, -52],
                [51, -34],
                [47, -31],
                [51, -17],
                [47, -14],
                [55, 11],
                [51, 15],
                [53, 21],
                [49, 25],
                [53, 38],
                [49, 42],
                [53, 56],
                [41, 62],
                [31, 63],
                [6, 60],
            ]
        )
        obj = shape(0.001 * mm, 0.030, 0.31, 2)
        self.assertEqual(obj.kind, "box")
        g = grips(obj)[0]
        self.assertLess(abs(np.sin(2 * g.yaw)), 0.12)
        self.assertGreater(g.open - g.width, 0.014)
        self.assertLess(np.linalg.norm(g.offset), 0.003)

    def test_coincident_supports_can_take_a_third_layer(self):
        goal = Goal("ring", np.zeros(2))
        bottom = package((0.068, 0.066), (0.118, 0.098), 0.041, 0)
        upper = package((0.069, 0.067), (0.112, 0.098), 0.038, 1)
        upper.support = bottom.height
        others = [bottom, upper] + [
            package(x, (0.108, 0.096), 0.042, i + 2)
            for i, x in enumerate([(-0.068, -0.066), (0.068, -0.066), (-0.068, 0.066)])
        ]
        target = package((0.36, 0.15), (0.12, 0.119), 0.044, 6)
        slots = ring_options(target, goal, others, others)
        self.assertTrue(any(slot.base == 1 for slot in slots))
        upper.support = 0.076  # no supporting box below the upper surface
        self.assertFalse(any(slot.base == 1 for slot in ring_options(target, goal, others, others)))

    def test_off_centre_cylinder_still_spans_the_diameter(self):
        from insert import round_floor
        from geometry import circles

        world = World()
        world.goal = goal = Goal("tree", np.array([0.011, -0.083]))
        center = np.array([0.552, -0.115])
        obj = Gift(center, circles(center, 0.0537), 0.046, 0.0, np.array([0.1074, 0.1074]), "round")
        boxes = [
            package((-0.17, -0.122), (0.179, 0.08), 0.054, 0),
            package((-0.058, 0.089), (0.111, 0.109), 0.039, 1),
        ]
        for o, a in zip(boxes, [0.213, 0.384]):
            o.poly = o.at(o.xy, a)
            o.yaw = a
        gs = list(source_grips(obj, boxes, True))
        sites = round_floor(obj, gs, goal, boxes, world)
        near = [g for _, g, s, alpha, turn, lead, d in sites if 151.0 < np.degrees(alpha) < 155.0]
        self.assertTrue(near)
        self.assertLess(np.linalg.norm(near[0].offset), 0.011)
        self.assertAlmostEqual(near[0].width, obj.size[0], delta=0.001)

    def test_grasp_opposite_faces(self):
        angles = 0.31 + np.arange(6) * np.pi / 3
        ring = np.column_stack((np.cos(angles), np.sin(angles))) * 0.057
        o = replace(package(size=(0.114, 0.099)), poly=ring, kind="contour")
        choices = opposing_faces(o)
        self.assertGreaterEqual(len(choices), 2)
        for g in choices:
            self.assertAlmostEqual(g.width, 0.057 * np.sqrt(3), delta=0.0007)
            self.assertLess(abs(np.cos(3 * (g.yaw - 0.31))), 0.015)
            self.assertLess(np.linalg.norm(g.offset), 0.0005)

    def test_tall_package_clears_inner_links(self):
        box = package(size=(0.114, 0.086), z=0.098)
        short = replace(box, height=0.04)
        high = next(source_grips(box, []))
        low = next(source_grips(short, []))
        self.assertGreater(high.height - low.height, 0.020)
        self.assertLessEqual(box.height - high.height, 0.0321)
        self.assertAlmostEqual(high.width, low.width, places=4)

    def test_rim_and_canopy(self):
        ring = Goal("ring", np.array([0.18, 0.0]))
        narrow = package(size=(0.18, 0.075))
        sites = ring_options(narrow, ring, [], [])
        self.assertTrue(sites)
        for s in sites:
            corners = narrow.at(s.xy, s.yaw)
            self.assertLess(np.linalg.norm(corners - ring.xy, axis=1).max(), 0.19)
        g = Goal("tree", np.zeros(2), profile=np.full((75, 48), 0.21))
        self.assertTrue(hit_tree(np.array([[0.02, 0, 0.04]]), g))
        self.assertFalse(hit_tree(np.array([[0.146, 0, 0.06]]), g))
        self.assertTrue(hit_tree(np.array([[0.146, 0, 0.17]]), g))
        self.assertFalse(hit_tree(np.array([[0.31, 0, 0.17]]), g))


class RetainedViews(unittest.TestCase):
    def test_late_rgb_stream_joins_on_valid_fresh_frame(self):
        from stand.sensors import Frames, Rig, NOW

        r = Rig()
        r.errors["left"] = "first frame timeout"
        r.feeds["left"] = SimpleNamespace(i=1)
        f = r.pending["left"] = Frames((9, 8))
        wrong = np.zeros((9, 8, 3), np.uint8)
        rgb = np.full((8, 9, 3), [7, 15, 29], dtype=np.uint8)
        f.push(NOW(), wrong)
        f.push(NOW() - 1.0, rgb)
        self.assertFalse(r.bundle()[0])
        self.assertFalse(r.rings)
        f.push(NOW(), rgb)
        fresh, times = r.bundle()
        self.assertEqual(set(fresh), {"left"})
        self.assertEqual(set(times), {"left"})
        self.assertFalse(r.pending)
        self.assertFalse(r.errors)
        np.testing.assert_array_equal(fresh["left"][0, 0], [29, 15, 7])

    def test_partial_burst_joins_only_recent_frames_at_rest(self):
        from station import at_rest

        cams = SimpleNamespace(rings=dict.fromkeys("abcd"))
        first = (dict(a=1, b=1, c=1), dict.fromkeys("abc", 1.0))
        later = (dict(b=2, c=2, d=2), dict.fromkeys("bcd", 1.2))
        ims, ts = at_rest(cams, lambda: 1.0, Mock(side_effect=[first, later]))
        self.assertEqual(ims, dict(a=1, b=2, c=2, d=2))
        self.assertEqual(ts, dict(a=1.0, b=1.2, c=1.2, d=1.2))
        old = (first[0], dict.fromkeys("abc", 0.2))
        self.assertEqual(at_rest(cams, lambda: 0.0, Mock(side_effect=[old, later])), later)
        cams.rings.pop("a")
        self.assertEqual(at_rest(cams, lambda: 1.0, Mock(side_effect=[later])), later)

    def test_merged_silhouettes_restore_only_an_isolated_fragment(self):
        from stand.edges import complete_lid

        class Camera:
            def __init__(self, x, y):
                self.eye = np.array([x, y, 0.8])

            @staticmethod
            def project(points, height):
                return points * 1000 + 128

        cams = dict(a=Camera(0.6, 0.2), b=Camera(-0.6, 0.3), c=Camera(-0.1, -0.5))
        seed = replace(package(size=(0.080, 0.040)), kind="contour")
        mask = np.zeros((5, 256, 256), np.float32)
        mask[0, 108:149, 88:169] = 1
        mask[2, 149:189, 88:169] = 1
        data = dict(
            proposals=[(k, seed) for k in cams], cams=cams, maps=dict.fromkeys(cams, mask)
        )
        whole = complete_lid(seed, data, [seed])
        np.testing.assert_allclose(whole.xy, [0, 0.020], atol=0.002)
        np.testing.assert_allclose(whole.size, [0.080, 0.080], atol=0.002)
        self.assertIs(complete_lid(seed, data, [seed, package([0, 0.049])]), seed)
        data["proposals"].pop()
        self.assertIs(complete_lid(seed, data, [seed]), seed)

    def test_straight_edges_need_independent_evidence_on_all_four_sides(self):
        from stand.edges import backed_box

        class Camera:
            @staticmethod
            def project(points, height):
                return points * 1000 + 100

        im = np.zeros((200, 200, 3), np.uint8)
        im[64:137, 48:153] = [108, 68, 147]
        cams = {"a": Camera(), "b": Camera()}
        raw = replace(package(), confidence=0.28, xy=np.array([0.008, 0]), kind="contour")
        props = [("a", raw), ("b", replace(raw, xy=-raw.xy))]
        fixed = backed_box(raw, props, cams, {"a": im, "b": im})
        self.assertEqual(fixed.kind, "box")
        np.testing.assert_allclose(fixed.xy, [0, 0], atol=1e-6)
        partial = im.copy()
        partial[125:] = partial[120]
        self.assertIs(backed_box(raw, props, cams, {"a": im, "b": partial}), raw)
        self.assertIs(backed_box(raw, props, cams, {"a": im}), raw)

    def test_release_at_source_on_wider_than_expected_contact(self):
        from stand.actor import Actor, GripperFault

        a = Actor.__new__(Actor)
        a.gaps = np.linspace(0.14, 0.0, 256)
        a.log, a.arm, a.opening = Mock(), Mock(), Mock(return_value="")
        w = a.width(5)
        with patch("stand.actor.check_edge", return_value="") as sweep:
            self.assertEqual(a.undo_grip(HOME, [], w, 5, None, []), 0)
            self.assertAlmostEqual(sweep.call_args.args[3], 0.14)
        with patch("stand.actor.check_edge", return_value="blocked"):
            with self.assertRaises(GripperFault):
                a.undo_grip(HOME, [], w, 5, None, [])
        with self.assertRaises(GripperFault):
            a.undo_grip(HOME, [], 0.14, 0, None, [])

    def test_large_release_requires_checked_sweep_and_exit(self):
        from stand.actor import Actor

        a = Actor.__new__(Actor)
        a.gaps = np.linspace(0.14, 0.0, 256)
        a.log = Mock()
        a.arm = Mock()
        a.opening = Mock(return_value="")
        opened = a.register(0.082)
        w = a.width(opened)
        with patch("stand.actor.check_edge", return_value=""):
            gap = a.release_gap(HOME, [], w, opened, None, [])
            self.assertGreater(a.width(gap) - w, 0.028)
        with patch(
            "stand.actor.check_edge",
            side_effect=lambda arm, goal, q, width, *_: "blocked" if width > w + 0.018 else "",
        ):
            gap = a.release_gap(HOME, [], w, opened, None, [])
            self.assertAlmostEqual(a.width(gap) - w, 0.016, delta=0.001)
        a.opening = Mock(return_value="obstacle")
        self.assertEqual(a.release_gap(HOME, [], w, opened, None, []), opened)

    def test_views_keep_the_camera_pose_at_exposure(self):
        from canopy import CrownViews

        bank = CrownViews()
        m = {3: np.ones((84, 92), dtype=np.uint8)}
        old_pose, new_pose = object(), object()
        v = Goal("tree", np.zeros(2), views=2)
        fused = replace(v, views=3)
        with (
            patch("perception.tree", return_value=fused) as fit,
            patch("canopy.volume", return_value=fused),
        ):
            self.assertIs(bank.combine(v, {"wrist": m}, {"wrist": old_pose}), v)
            self.assertIs(
                bank.combine(v, {"left": m, "right": m}, {"left": new_pose, "right": new_pose}), fused
            )
            _, cameras = fit.call_args.args
            self.assertIs(cameras["wrist"], old_pose)
            self.assertIs(cameras["left"], new_pose)
            for _ in range(4):
                bank.combine(None, {}, {})
            fit.reset_mock()
            self.assertIs(bank.combine(v, {"left": m}, {"left": new_pose}), v)
            fit.assert_not_called()
            jump = replace(v, xy=np.array([0.05, 0.0]))
            bank.combine(jump, {"right": m}, {"right": new_pose})
            self.assertEqual(set(bank.slots), {"right"})
            bank.combine(Goal("ring", v.xy), {}, {})
            self.assertFalse(bank.slots)

    def test_extra_looks_are_bounded_and_optional(self):
        for names, expected in [
            (("left", "wrist", "right"), [True, True, False, False]),
            (("left", "right"), [False] * 4),
        ]:
            w = World()
            seen = Observation([], Goal("tree", np.zeros(2), views=2), names=names)
            requests = []
            for _ in range(4):
                w.update(seen)
                requests.append(w.improve_view)
            self.assertEqual(requests, expected)
            self.assertEqual(w.goal.views, 2)

    def test_ring_keeps_support_even_when_a_piece_of_it_is_visible(self):
        w = World()
        w.goal = Goal("ring", np.zeros(2))
        base = package([0.066, 0.066], (0.12, 0.103))
        w.add(base)
        w.add(replace(package([0.067, 0.068], (0.10, 0.095)), support=base.height))
        strip = replace(
            package([0.011, 0.112], (0.084, 0.072)), views=2, kind="contour", confidence=0.31
        )
        w.update(Observation([strip], w.goal))
        self.assertIs(w.objects[0], base)
        self.assertEqual(len(w.objects), 2)


class FinalMoves(unittest.TestCase):
    def fixture(self, name, hidden):
        from scenes import load

        obs = load(Path(__file__).with_name(name + ".json"))
        w = World()
        w.goal = obs.goal
        for o in obs.gifts:
            w.add(o)
        w.hidden = hidden
        w.moves = len(w.bases)
        p = Planner()
        self.addCleanup(p.close)
        return p, w

    def test_keep_a_free_platform_for_a_box(self):
        p, w = self.fixture("late_ring", {2, 5})
        self.assertEqual(len(w.bases), 5)
        a = p.choose(w, HOME, 0.026, 6)
        self.assertIsNotNone(a)
        self.assertEqual(a.drop.bottom, 0)
        self.assertEqual(a.obj.kind, "contour")
        w.predict(a)
        b = p.choose(w, HOME, 0.026, 6)
        self.assertIsNotNone(b)
        self.assertEqual(b.obj.kind, "box")
        self.assertGreater(b.drop.bottom, 0.03)
        w.predict(b)
        self.assertEqual(len(w.bases), 7)

    def test_open_transit_preserves_pickup(self):
        from insert import choose
        from stand.schedule import check_edge, open_transit
        from sorbonne.model import fk, last, gap

        p, w = self.fixture("high_branch", {1, 2, 3, 5})
        p.arm.guard.stand_margin = 0.003
        obj = w.objects[6]
        a = choose(p, w, HOME, 0.026, 8, focus=obj)
        self.assertIsNotNone(a)
        block = compile_move(a, HOME)[0]
        gaps = np.array([gap(last(fk(HOME, float(i)))) for i in range(256)])
        width = gaps[np.argmin(abs(gaps - a.grip.open))]
        others = obstacles(w, a)
        before = [s for _, s in block["stops"]]
        self.assertTrue(check_edge(p.arm, w.goal, HOME, width, before, others))
        after = open_transit(p.arm, w.goal, block, width, others, 0.22)
        self.assertIsNotNone(after)
        self.assertFalse(check_edge(p.arm, w.goal, HOME, width, [s for _, s in after["stops"]], others))
        np.testing.assert_allclose(block["q"][-1], after["q"][-1], atol=1e-9)
        self.assertEqual(after["stops"][0][1].phase, "approach-side")

    def test_fingers_can_settle_on_the_planned_faces(self):
        from stand.actor import Actor
        from sorbonne.model import gap, last, fk

        a = Actor.__new__(Actor)
        a.api = SimpleNamespace(grip=SimpleNamespace(SPEED=12))
        a.gaps = np.array([gap(last(fk(HOME, float(i)))) for i in range(256)])
        first = dict(ACT=1, STA=3, FLT=0, GTO=1, OBJ=2, PRE=122, POS=91, SPE=12, FOR=0)
        after = dict(first, POS=100)
        self.assertFalse(a.stable(first, after))
        self.assertTrue(a.retained(first, after, 0.0812))
        self.assertFalse(a.retained(first, after, 0.091))
        self.assertFalse(a.retained(after, first, 0.0876))
        self.assertFalse(a.retained(dict(first, PRE=102), dict(after, PRE=102), 0.0812))
        for k, value in dict(ACT=0, STA=2, FLT=5, GTO=0, OBJ=3, PRE=129, POS=112, SPE=18, FOR=4).items():
            self.assertFalse(a.retained(first, {**after, k: value}, 0.0812))

    def test_unexpected_slip_can_only_be_released_at_initial_lift_off(self):
        from stand.actor import Actor
        from arm import Way

        actor = Actor.__new__(Actor)
        block = dict(q=np.tile(HOME, (12, 1)), stops=[(5, Way("lift", HOME, 0.08, 0.08))])
        self.assertTrue(actor.at_lift_off(HOME, block, 1))
        self.assertFalse(actor.at_lift_off(HOME, block, 8))
        self.assertFalse(actor.at_lift_off(HOME + 0.012, block, 1))
        with patch("arm.center", side_effect=[np.array([0.0, 0.0, 0.018]), np.zeros(3)]):
            self.assertFalse(actor.at_lift_off(HOME, block, 1))
        with patch("arm.center", side_effect=[np.array([0.004, 0.0, 0.002]), np.zeros(3)]):
            self.assertFalse(actor.at_lift_off(HOME, block, 1))

    def test_resume_requires_consistent_signals_and_checked_motion(self):
        from stand.actor import Actor
        from arm import Way
        from stand.schedule import edge

        a = Actor.__new__(Actor)
        a.api = SimpleNamespace(grip=SimpleNamespace(SPEED=12))
        a.arm = Mock()
        a.tcps = 0.22
        a.gaps = np.linspace(0.14, 0.0, 256)
        r = dict(ACT=1, STA=3, FLT=0, GTO=1, OBJ=2, PRE=130, POS=114, SPE=12, FOR=0)
        self.assertTrue(a.stable(r, dict(r, POS=116)))
        for k, value in dict(ACT=0, STA=2, FLT=5, GTO=0, OBJ=3, PRE=129, POS=124, SPE=15, FOR=3).items():
            self.assertFalse(a.stable(r, {**r, k: value}))
        end = HOME.copy()
        end[-1] += 0.14
        b = edge(HOME, [Way("carry", end, 0.08, 0.08)], "deliver", a.tcps)
        i = len(b["q"]) // 2
        pose = b["q"][i].copy()
        with patch("stand.actor.check_edge", return_value="") as checked:
            new = a.continuation(pose, b, i, 0.08, None, ())
            checked.assert_called_once()
            np.testing.assert_allclose(new["q"][0], pose, atol=1e-12)
            np.testing.assert_allclose(new["q"][-1], end, atol=1e-12)
            self.assertLess(statistics(new)["max_accel"], 1.5)
            self.assertIsNone(a.continuation(pose + 0.005, b, i, 0.08, None, ()))
        with patch("stand.actor.check_edge", return_value="branch"):
            self.assertIsNone(a.continuation(pose, b, i, 0.08, None, ()))


class Association(unittest.TestCase):
    def setUp(self):
        self.w = World()
        self.g = Goal("tree", np.zeros(2))
        self.o = package((0.18, 0.0))
        self.w.update(Observation([self.o], self.g, names=tuple(rig(HOME))))

    def test_obscured_lower_branches(self):
        w = self.w
        names = tuple(rig(HOME))
        w.moves = 3
        w.update(Observation([], replace(self.g, clearance=0.069), names=names))
        self.assertEqual(w.goal.clearance, 0.12)
        w.update(Observation([], replace(self.g, xy=np.array([0.03, 0.0]), clearance=0.11), names=names))
        self.assertEqual(w.goal.clearance, 0.11)

    def test_goal_jump_after_occlusion_is_confirmed_by_a_second_frame(self):
        w = self.w
        w.moves = 5
        names = ("left", "wrist", "right")
        jump = Observation([], replace(self.g, xy=np.array([-0.083, -0.012])), names=names)
        w.update(jump)
        np.testing.assert_allclose(w.goal.xy, [0.0, 0.0])
        self.assertIsNotNone(w.provisional)
        w.update(Observation([], self.g, names=names))
        self.assertIsNone(w.provisional)
        w.update(jump)
        w.update(jump)
        np.testing.assert_allclose(w.goal.xy, jump.goal.xy)
        self.assertIsNone(w.provisional)

    def test_obscured_lid_on_support_keeps_its_width(self):
        self.o.support = 0.032
        self.o.confidence = 0.26
        self.o.xy += np.array([0.020, 0.0])
        self.o.poly += np.array([0.020, 0.0])
        piece = package((0.215, 0.015), (0.098, 0.026), z=0.071)
        piece.confidence = 0.77
        self.w.update(Observation([piece], self.g))
        self.assertIs(self.w.objects[0], self.o)
        self.assertIn(self.o.uid, self.w.hidden)

    def test_stationary_package_keeps_full_outline_despite_high_scoring_strip(self):
        base = replace(
            package([0.19, 0.219], [0.11, 0.084], 0.036), kind="contour", views=4, confidence=0.42
        )
        clip = replace(
            package([0.211, 0.213], [0.083, 0.061], 0.036), kind="contour", views=4, confidence=0.70
        )
        w = World()
        w.goal = Goal("tree", np.array([0.0, -0.059]))
        w.add(base)
        w.update(Observation([clip], w.goal))
        self.assertIs(w.objects[0], base)
        self.assertEqual(w.targets, [base])
        w.displaced.add(base.uid)
        w.update(Observation([clip], w.goal))
        self.assertIs(w.objects[0], clip)
        self.assertNotIn(base.uid, w.displaced)

    def test_fragment_is_not_a_second_gift(self):
        small = package((0.218, 0.0), (0.028, 0.069))
        self.assertTrue(partial(self.o, small))
        self.w.update(Observation([small], self.g))
        self.assertFalse(self.w.active)
        self.assertEqual(len(self.w.bases), 1)
        self.assertAlmostEqual(self.w.objects[0].xy[0], 0.18)

    def test_weak_jump_under_branches(self):
        # Partial views may merge two facets into a different low-confidence outline.
        w = self.w
        ghost = replace(
            package((0.212, 0.068), (0.117, 0.076), 0.050), kind="contour", confidence=0.27, views=2
        )
        w.update(Observation([ghost], self.g))
        self.assertFalse(w.targets)
        self.assertIn(self.o.uid, w.hidden)
        self.assertEqual(len(w.bases), 1)
        # A coherent observation of the original box outside must still win.
        w.update(Observation([package((0.242, 0.005))], self.g))
        self.assertEqual(len(w.targets), 1)
        self.assertNotIn(self.o.uid, w.hidden)

    def test_two_losses_cannot_claim_one_observation(self):
        w = self.w
        outside = [package((x, -0.16)) for x in [-0.49, -0.36, 0.18, 0.28, 0.38, 0.48]]
        for a in outside:
            w.add(a)
        w.displaced.update([1, 2])
        obs = Observation([self.o, *deepcopy(outside[2:]), package((-0.18, -0.16))], self.g)
        w.update(obs)
        self.assertEqual(len(w.displaced), 1)
        self.assertEqual(len({tuple(a.xy) for a in w.objects}), 7)

    def test_routes_reset_on_measured_motion(self):
        w = self.w
        a = package((-0.42, 0.105))
        w.add(a)
        w.failed_routes[a.uid] = [(0.2, np.zeros(2))]
        w.update(Observation([self.o, package((-0.419, 0.107))], self.g))
        self.assertIn(a.uid, w.failed_routes)
        w.update(Observation([self.o, package((-0.394, 0.109))], self.g))
        self.assertNotIn(a.uid, w.failed_routes)

    def test_displaced_and_reobserved(self):
        w = self.w
        a = package((-0.4, 0.135))
        w.add(a)
        w.displaced.add(a.uid)
        w.update(Observation([self.o], self.g))
        self.assertIn(a.uid, w.hidden)
        self.assertFalse(w.targets)
        w.update(Observation([self.o, package((-0.324, 0.072))], self.g))
        self.assertEqual([o.uid for o in w.targets], [a.uid])
        self.assertAlmostEqual(w.targets[0].xy[0], -0.324)


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = Vision()
        cls.planner = Planner()
        cls.frames = {}
        for mode in ("ring", "tree"):
            images, q, qs = folder_observation(FIXTURES / mode)
            obs = cls.v.detect(images, q, qs)
            w = World()
            w.update(obs)
            p = cls.planner.choose(w, q, 0.085)
            cls.frames[mode] = images, q, w, p

    @classmethod
    def tearDownClass(cls):
        cls.planner.close()

    def test_slide_over_initial_support_returns_a_miss_and_releases_once(self):
        from stand.actor import Actor
        from sorbonne.model import gap, last, fk

        _, q, world, plan = self.frames["ring"]
        actor = Actor.__new__(Actor)
        actor.gaps = np.array([gap(last(fk(HOME, float(i)))) for i in range(256)])
        actor.arm = self.planner.arm
        actor.log = Mock()
        actor.api = SimpleNamespace(grip=SimpleNamespace(SPEED=12), driver=Mock())
        actor.tcps = 0.22
        pos = actor.register(plan.grip.width)
        closed = pos + 20
        opened = actor.register(plan.grip.open)
        held = dict(ACT=1, STA=3, FLT=0, GTO=1, OBJ=2, PRE=closed, POS=pos, SPE=12, FOR=0)
        shifted = dict(held, POS=pos + 12)
        free = dict(held, OBJ=3, POS=opened, PRE=opened)
        blocks = compile_move(plan, q)
        pick = blocks[0]["q"][-1]
        actor.position = Mock(side_effect=[q, pick])
        actor.perform = Mock(side_effect=[pick, ValueError("_FAIL_LOAD")])
        actor.read = Mock(side_effect=[shifted, shifted])
        actor.fingers = Mock(side_effect=[free, held, free])
        actor.go_back = Mock(return_value=q)
        ok, _, state = actor.execute(
            plan, q, free, world.goal, (blocks, opened, closed), obstacles(world, plan)
        )
        self.assertFalse(ok)
        self.assertEqual(state["OBJ"], 3)
        self.assertEqual(actor.read.call_count, 2)
        self.assertEqual(actor.fingers.call_count, 3)
        self.assertTrue(actor.fingers.call_args.kwargs["release"])
        self.assertEqual(actor.perform.call_count, 2)
        self.assertIn("early_slip", [x.args[0] for x in actor.log.call_args_list])
        actor.go_back.assert_called_once()

    def test_both_pick_and_place(self):
        for mode, (images, q, w, p) in self.frames.items():
            self.assertEqual(w.goal.mode, mode)
            self.assertEqual(len(w.objects), 7)
            self.assertIsNotNone(p)
            others = obstacles(w, p)
            phases = [s.phase for s in p.steps]
            self.assertLess(phases.index("lift"), phases.index("carry"))
            self.assertLess(phases.index("carry"), phases.index("release"))
            self.assertIn("insert", phases) if mode == "tree" else self.assertNotIn("insert", phases)
            self.assertTrue(self.planner.arm.check(q, 0.085, p.steps))
            self.assertFalse(payload_reason(p.obj, p.steps, w.goal, others))
            self.assertFalse(swept_tree(q, 0.085, p.steps, w.goal))
            self.assertFalse(neighbours(q, 0.085, p.steps, others))
            np.testing.assert_allclose(p.steps[-1].q, HOME)
            world = deepcopy(w)
            world.predict(p)
            self.assertEqual(len(world.bases), 1)

    def test_any_single_feed_missing(self):
        for mode, (images, q, w, p) in self.frames.items():
            maps = self.v.maps(images)
            with patch.object(self.v, "maps", side_effect=lambda im: {k: maps[k] for k in im}):
                for k, bad in zip(
                    images, [None, np.zeros_like(images["right"]), np.empty((0, 0, 3)), False]
                ):
                    with self.subTest(mode=mode, missing=k):
                        ob = self.v.detect({**images, k: bad}, q)
                        self.assertEqual(ob.goal.mode, mode)
                        self.assertEqual(len(ob.names), 3)
                        self.assertGreaterEqual(len(ob.gifts), 6)

    def test_extra_view_and_return(self):
        for mode, (images, q, w, p) in self.frames.items():
            view = viewpoint(self.planner, w, q, 0.085)
            self.assertIsNotNone(view)
            self.assertGreater(np.linalg.norm(center(view.q, 0.085) - center(q, 0.085)), 0.08)
            self.assertIsNotNone(viewpoint(self.planner, w, view.q, 0.085, home=True))
            self.assertFalse(swept_tree(q, 0.085, [view], w.goal))
            self.assertFalse(neighbours(q, 0.085, [view], w.objects))

    def test_125_hz_paths(self):
        for mode, (images, q, w, p) in self.frames.items():
            path = compile_move(p, q)
            self.assertEqual([b["phase"] for b in path], ["fetch", "deliver", "withdraw"])
            prev = q
            for b in path:
                self.assertEqual(b["dt"], 0.008)
                np.testing.assert_allclose(prev, b["q"][0])
                prev = b["q"][-1]
                s = statistics(b)
                self.assertLessEqual(s["tcp"], 0.2203)
                self.assertLessEqual(s["accel"], 0.561)
                self.assertLessEqual(s["max_joint"], 0.676)
                self.assertLessEqual(s["max_accel"], 1.481)
            np.testing.assert_allclose(prev, HOME)

    def test_stale_then_fresh(self):
        a = Pilot(threaded=False)
        self.addCleanup(a.close)
        obs = feedback(t=2.0)
        a.min_stamp = 1.94
        obs["images"] = {"left": None}
        with patch.object(a, "think", return_value=("incomplete-views", None)) as f:
            a.tick(obs)
            self.assertFalse(f.called)
            obs["time"] = 2.10
            a.tick(obs)
            self.assertEqual(f.call_count, 1)
            self.assertFalse(a.done)

    def test_first_lift_uses_measured_headroom(self):
        from insert import approach

        xy = np.array([-0.144, -0.122])
        dims = np.array([0.057, 0.044])
        angle = -1.26
        obj = Gift(xy, rect(xy, dims, angle), 0.093, angle, dims, "box", 0.76, 3, 0)
        profile = np.full((75, 48), 0.048)
        profile[:17] = 0.20
        tree = Goal("tree", xy + np.array([0.22, 0.064]), clearance=0.117, profile=profile)
        g = min(source_grips(obj, []), key=lambda a: abs(a.yaw - angle))
        entry, why = approach(self.planner.arm, HOME, 0.085, obj, g, tree, [], 0.21, 1, 0, False)
        self.assertIsNotNone(entry, why)
        path = [center(s.q, g.width) for s in entry.motion.seq if s.phase == "lift"]
        self.assertEqual(len(path), 3)
        self.assertGreater(path[0][2] - g.height, 0.005)
        self.assertLess(path[1][2] - g.height + obj.height, tree.clearance - 0.012)
        self.assertGreater(np.linalg.norm(path[1][:2] - tree.xy), np.linalg.norm(xy - tree.xy) + 0.03)
        self.assertGreater(path[-1][2], 0.25)

    def test_stand_resumes_with_three_views(self):
        images, q, w, p = self.frames["ring"]
        cams = SimpleNamespace(rings=images, errors={})
        partial = {k: im for k, im in images.items() if k != "wrist"}
        opts = SimpleNamespace(seconds=420.0, moves=1)
        seq = iter([{}, partial, partial, partial])
        seen = Observation(deepcopy(w.objects), deepcopy(w.goal), names=tuple(partial))
        vision = Mock()
        vision.detect.side_effect = [Observation([], None, names=tuple(partial)), seen, seen]
        solver = SimpleNamespace(world=World(), vision=vision, planner=Mock())
        solver.planner.choose.return_value = p
        log = Mock()
        actor = Mock()
        g = dict(POS=128)
        actor.start.return_value = (q, g)
        actor.position.return_value = q
        actor.width.return_value = 0.085
        actor.prepare.return_value = (([dict(seconds=12.0)], 111, 138), "")
        actor.execute.return_value = (False, q, g)
        session(
            opts,
            log,
            solver,
            actor,
            cams,
            clock=lambda: 0.0,
            exposure=lambda *args: (next(seq), {}),
            pause=lambda t: None,
        )
        actor.execute.assert_called_once()
        self.assertEqual(solver.world.moves, 1)
        self.assertEqual(vision.detect.call_count, 3)
        self.assertIn("waiting_for_frames", [call.args[0] for call in log.log.call_args_list])
        self.assertIn("miss", [call.args[0] for call in log.log.call_args_list])

    def test_second_angle_is_for_ambiguous_partial_coverage_only(self):
        from station import needs_angle

        obj = SimpleNamespace(uid=5, views=2, confidence=0.25)
        partial = ["left", "wrist", "shoulder_down"]
        self.assertTrue(needs_angle(obj, partial, set()))
        self.assertFalse(needs_angle(obj, partial, {5}))
        self.assertFalse(needs_angle(obj, partial + ["right"], set()))
        self.assertFalse(needs_angle(obj, ["left", "right"], set()))
        obj.views = 3
        self.assertFalse(needs_angle(obj, partial, set()))
        obj.views, obj.confidence = 2, 0.72
        self.assertTrue(needs_angle(obj, partial, set(), eccentric=True))
        self.assertFalse(needs_angle(obj, partial, {5}, eccentric=True))
        self.assertFalse(needs_angle(obj, partial + ["right"], set(), eccentric=True))
        self.assertFalse(needs_angle(obj, partial, set()))

    def test_weak_measurement_does_not_cause_repeated_view_changes(self):
        images, q, w, p = deepcopy(self.frames["ring"])
        p.obj.views, p.obj.confidence = 2, 0.24
        images.pop("right")
        actor, planner, log = Mock(), Mock(), Mock()
        g = dict(POS=128)
        actor.start.return_value = (q, g)
        actor.position.return_value = q
        actor.go_back.return_value = q
        actor.width.return_value = 0.085
        actor.prepare.return_value = (([dict(seconds=19.0)], 98, 123), "")
        actor.execute.return_value = (True, q, g)
        planner.choose.return_value = p
        vision = Mock()
        vision.detect.return_value = Observation(w.objects, w.goal, names=tuple(images))
        with patch("station.viewpoint", return_value=SimpleNamespace(q=q)) as look:
            session(
                SimpleNamespace(seconds=420, moves=1),
                log,
                SimpleNamespace(world=World(), vision=vision, planner=planner),
                actor,
                SimpleNamespace(rings=images, errors={}),
                exposure=lambda *args: (images, {}),
                clock=lambda: 0.0,
            )
        look.assert_called_once()
        actor.go_back.assert_called_once()
        self.assertEqual(planner.choose.call_count, 2)
        actor.prepare.assert_called_once()
        actor.execute.assert_called_once()

    def test_stand_budget_avoids_starting_incomplete_transfer(self):
        images, q, w, p = self.frames["tree"]
        actor, planner, log = Mock(), Mock(), Mock()
        actor.start.return_value = (q, dict(POS=128))
        actor.position.return_value = q
        actor.width.return_value = 0.085
        actor.prepare.return_value = (([dict(seconds=23.0)], 120, 146), "")
        planner.choose.return_value = p
        v = Mock()
        v.detect.return_value = Observation(deepcopy(w.objects), deepcopy(w.goal), names=tuple(images))
        session(
            SimpleNamespace(seconds=19, moves=0),
            log,
            SimpleNamespace(world=World(), vision=v, planner=planner),
            actor,
            SimpleNamespace(rings=images, errors={}),
            exposure=lambda *args: (images, {}),
            clock=lambda: 0.0,
        )
        actor.execute.assert_not_called()
        self.assertIn("budget", [call.args[0] for call in log.log.call_args_list])

    def test_slow_progress(self):
        p = self.frames["ring"][-1]
        x = Executor()
        x.load(p, 0.0)
        for i in range(100):
            o = feedback(HOME + (p.steps[0].q - HOME) * i / 105.0, t=i * 0.12, speed=0.018)
            x.advance(o)
        self.assertFalse(x.recovering)
        self.assertIsNone(x.error)

    def test_lost_gift_needs_fresh_coordinates(self):
        images, q, w, p = self.frames["ring"]
        world = deepcopy(w)
        world.predict(p, False, "lost")
        self.assertNotIn(p.obj.uid, [o.uid for o in world.targets])
        world.update(Observation(deepcopy(w.objects), w.goal, names=tuple(images)))
        self.assertIn(p.obj.uid, [o.uid for o in world.targets])

    def test_grasp_feedback(self):
        p = self.frames["tree"][-1]
        for case in ("nominal", "empty", "lost"):
            x = Executor()
            x.load(p, 0.0)
            o = feedback()
            for k in range(210):
                cmd = x.advance(o)
                if cmd is None:
                    break
                q, w = cmd
                if w == 0 and case != "empty":
                    w = 0 if case == "lost" and x.stage.phase == "carry" else p.grip.width
                o = feedback(q, w, (k + 1) * 0.128)
            self.assertIsNone(cmd)
            self.assertEqual(x.success, case == "nominal")
            self.assertEqual(x.error, None if case == "nominal" else case)
            np.testing.assert_allclose(o["q"], HOME)

    def test_blocked_withdrawal_reobserves(self):
        p = self.frames["ring"][-1]
        x = Executor()
        x.load(p, 0.0)
        x.success = True
        x.steps.clear()
        x.steps.append(next(s for s in p.steps if s.phase == "withdraw"))
        o = feedback()
        o["motion_blocked"] = True
        for k in range(10):
            o["time"] = k * 0.8
            if x.advance(o) is None:
                break
        self.assertTrue(x.success)
        self.assertFalse(x.steps)
        self.assertEqual(x.error, "withdraw-blocked")

    def test_return_from_alternate_view(self):
        im, q, w, p = self.frames["tree"]
        start = viewpoint(self.planner, w, q, 0.085).q
        past = p.steps[: next(i for i, s in enumerate(p.steps) if s.phase == "lower")]
        for loaded in (True, False):
            path = retreat(p, past, feedback(past[-1].q), loaded, start_q=start)
            np.testing.assert_allclose(path[-1].q, start)
            self.assertEqual(any(s.phase == "return-release" for s in path), loaded)
            self.assertFalse(any(s.phase == "pick" for s in path))


if __name__ == "__main__":
    unittest.main(verbosity=2)
