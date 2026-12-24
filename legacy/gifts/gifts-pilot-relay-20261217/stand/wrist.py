"""Verify the selected footprint in stationary, calibrated close-up RGB images."""
from dataclasses import replace
import time

import cv2 as cv
import numpy as np
from geometry import rect, rig, rot
from perception import poly_sample


class Uncertain(Exception):
    """The current close-up does not justify a descent."""


def profiles(cam, im, xy, z):
    uv = cam.project(xy.reshape(-1, 2), z).reshape(xy.shape).astype("f")
    valid = ((uv >= 2) & (uv < cam.wh - 2)).all((1, 2))
    rgb = cv.remap(im, uv, None, cv.INTER_LINEAR).astype("f")
    return rgb, valid


def box_fit(obj, cam, im, grip):
    # All distances refer to the estimated top plane. Measuring on the
    # table plane biases the result for tall boxes and stacked objects.
    axes = rot(obj.yaw)
    closing = int(np.argmax(abs(rot(grip.yaw)[:, 0] @ axes)))
    shift = np.arange(-40, 41) * 0.0005
    delta = np.zeros(2)
    size = obj.size.copy()
    for axis in (0, 1):
        spans = np.linspace(-0.41, 0.41, 51) * obj.size[1 - axis]
        sides = []
        for sign in (-1, 1):
            xy = np.stack(np.meshgrid(sign * obj.size[axis] / 2 + shift, spans), axis=-1)
            if axis:
                xy = xy[:, :, ::-1]
            xy = obj.xy + np.einsum("...i,ji->...j", xy, axes)
            rgb, valid = profiles(cam, im, xy, obj.support + obj.height)
            if valid.sum() < 24:
                if axis == closing:
                    raise Uncertain("обрезан край со стороны пальца")
                continue
            # A printed detail usually covers only a fraction of the edge.
            diff = np.linalg.norm(rgb[valid, 4:] - rgb[valid, :-4], axis=2)
            score = np.minimum(1, diff / 45).mean(0)
            peak = int(score.argmax())
            competing = score[abs(np.arange(len(score)) - peak) > 12].max()
            if score[peak] < 0.48 or score[peak] - competing < 0.065 or peak in (0, len(score)-1):
                raise Uncertain("неоднозначная граница крышки")
            sides.append(shift[peak + 2])
        if not sides:
            raise Uncertain("не виден торец")
        if len(sides) == 2:
            size[axis] += sides[1] - sides[0]
        delta[axis] = np.mean(sides)
    if np.any(abs(size - obj.size) > np.minimum(0.012, 0.25 * obj.size)):
        raise Uncertain("размер расходится с обзором")
    xy = obj.xy + axes @ delta
    return replace(obj, xy=xy, size=size, poly=rect(xy, size, obj.yaw))


def contour_fit(obj, cam, im):
    # Match the entire measured silhouette by translation, keeping curved
    # outlines and recesses. Require evidence in all four quadrants.
    pts = poly_sample(obj.poly, 96)
    tangent = np.roll(pts, -2, axis=0) - np.roll(pts, 2, axis=0)
    normal = tangent[:, ::-1] * [1, -1]
    normal /= np.maximum(1e-8, np.linalg.norm(normal, axis=1, keepdims=True))
    offsets = np.mgrid[-16:17, -16:17].reshape(2, -1).T * 0.001
    positions = pts[:, None] + offsets
    values = []
    use = np.ones(len(pts), bool)
    for sign in (-1, 1):
        rgb, valid = profiles(cam, im, positions + normal[:, None] * sign * 0.002, obj.support + obj.height)
        values.append(rgb)
        use &= valid
    contrast = np.minimum(1, np.linalg.norm(values[0] - values[1], axis=2) / 55)
    quadrants = []
    for axis in (0, 1):
        for sign in (-1, 1):
            ids = use & (sign * normal[:, axis] > 0.60)
            if ids.sum() < 6:
                raise Uncertain("контур обрезан")
            quadrants.append(contrast[ids].mean(0))
    score = np.mean(quadrants, axis=0)
    best = int(score.argmax())
    d = offsets[best]
    other = score[np.linalg.norm(offsets - d, axis=1) > 0.007].max()
    if score[best] < 0.53 or min(x[best] for x in quadrants) < 0.32 or score[best] - other < 0.06:
        raise Uncertain("неоднозначный контур")
    return replace(obj, xy=obj.xy + d, poly=obj.poly + d)


def measure(obj, grip, q, frames):
    cam = rig(q)["wrist"]
    results = []
    for im in frames:
        if im is None or im.shape != (*cam.wh[::-1], 3) or im.dtype != np.uint8:
            raise Uncertain("нет калиброванного кадра")
        found = box_fit(obj, cam, im, grip) if obj.kind == "box" else contour_fit(obj, cam, im)
        if np.linalg.norm(found.xy - obj.xy) > min(0.015, 0.45 * min(obj.size)):
            raise Uncertain("слишком большое смещение")
        results.append(found)
    if len(results) != 2 or np.max(np.linalg.norm(results[0].poly - results[1].poly, axis=1)) > 0.003:
        raise Uncertain("кадры не согласуются")
    a, b = results
    return replace(a, xy=(a.xy+b.xy)/2, size=(a.size+b.size)/2, poly=(a.poly+b.poly)/2)


def capture(cameras, since, clock=time.monotonic, pause=time.sleep):
    frames, stamps = [], []
    while clock() < since + 1.0:
        images, times = cameras.bundle(after=since)
        t = times.get("wrist")
        if ("wrist" in images and t is not None and since < t <= clock()
                and (not stamps or t > stamps[-1] + 0.025)):
            frames.append(images["wrist"])
            stamps.append(t)
            if len(frames) == 2:
                return frames, stamps
        pause(0.012)
    raise Uncertain("нет двух свежих кадров с запястья")

def translate(plan, updated):
    """Shift the pickup and lift only. Preserve grip, carry route and destination."""
    from arm import fast, ik
    from geometry import T

    offset = T[:3, :2] @ (updated.xy - plan.obj.xy)
    above = next(i for i, step in enumerate(plan.steps) if step.phase == "above")
    steps = []
    for step in plan.steps[above:]:
        if step.phase in ("above", "approach", "pick", "grip", "lift"):
            tcp = fast(step.q)[0]
            tcp[:3, 3] += offset
            joints = ik(tcp, step.q)
            if joints is None:
                raise Uncertain("нет решения кинематики")
            step = replace(step, q=joints)
        steps.append(step)
    return replace(plan, obj=updated, steps=steps)


def checked_tail(world, actor, plan, updated, q, g):
    from collision import payload_reason
    from stand.schedule import check_edge

    others = [o for o in world.objects if o.uid != updated.uid]
    new = translate(plan, updated)
    why = payload_reason(updated, new.steps, world.goal, others)
    if why:
        raise Uncertain(why)
    run, why = actor.prepare(new, q, g, world.goal, others)
    if not run:
        raise Uncertain(why)
    if updated.kind == "box":
        # Before closing, the swept open fingers must clear the measured lid.
        fetch = [s for _, s in run[0][0]["stops"]]
        why = check_edge(actor.arm, world.goal, q, min(actor.width(g["POS"]), 0.14), fetch, [updated])
        if why:
            raise Uncertain(why)
    return new, run

def inspect(job, index, pilot, actor, cameras, plan, prepared, q, g, deadline, clock=time.monotonic):
    """Execute only the already checked prefix to 'above'. No descent on rejection."""
    from arm import Way
    from stand.actor import NeedsView
    from stand.schedule import check_edge, edge

    world = pilot.world
    fetch = prepared[0][0]
    steps = [s for _, s in fetch["stops"]]
    stop = next((i for i, s in enumerate(steps) if s.phase == "above"), None)
    if stop is None or any(s.phase in ("approach", "pick") for s in steps[:stop]):
        raise RuntimeError("В маршруте нет верхней точки предзахвата")
    prefix = steps[:stop + 1]
    if np.max(abs(q - actor.position())) > 0.0018:
        raise NeedsView()
    g = actor.fingers(g, q, prepared[1])
    width = min(actor.width(g["POS"]), 0.14)
    why = check_edge(actor.arm, world.goal, q, width, prefix, world.objects)
    if why:
        raise RuntimeError("Препятствие на пути к предзахвату " + why)
    back = prefix[:-1][::-1] + [Way("observe", q, width, width)]
    q = actor.perform(edge(q, prefix, "pregrasp", actor.tcps))
    updated = plan.obj
    try:
        # Start the exposure window after the controller reports rest.
        frames, stamps = capture(cameras, clock(), clock)
        current = actor.position()
        if np.max(abs(current - q)) > 0.0018:
            raise RuntimeError("Поза изменилась во время съёмки предзахвата")
        q = current
        path = job.path / f"pregrasp-{index:03d}"
        path.mkdir()
        for i, frame in enumerate(frames):
            if not cv.imwrite(str(path / f"wrist-{i}.png"), frame[:, :, ::-1]):
                raise OSError("Не удалось сохранить кадр предзахвата")
        job.log("wrist_frames", uid=plan.obj.uid, path=str(path), stamps=stamps, q=q)
        updated = measure(plan.obj, plan.grip, q, frames)
    except Uncertain as exc:
        # A weak image supplies no correction. Keep the original coordinates.
        job.log("wrist_unchanged", uid=plan.obj.uid, issue=str(exc))
    else:
        job.log("wrist_fit", uid=updated.uid, xy=updated.xy, shift=updated.xy-plan.obj.xy,
                size=updated.size, previous=plan.obj.size)
    try:
        if updated is plan.obj:
            tail = steps[stop+1:]
            why = check_edge(actor.arm, world.goal, q, width, tail, world.objects if updated.kind == "box"
                             else [o for o in world.objects if o.uid != updated.uid])
            if why:
                raise Uncertain(why)
            blocks, opened, closed = prepared
            run = ([edge(q, tail, "fetch", actor.tcps), *blocks[1:]], opened, closed)
            new = plan
        else:
            new, run = checked_tail(world, actor, plan, updated, q, g)
        if clock() + sum(b["seconds"] for b in run[0]) + 7.0 > deadline:
            raise Uncertain("мало времени для переноса")
    except Uncertain as exc:
        job.log("wrist_skip", uid=plan.obj.uid, issue=str(exc))
        return None, None, actor.go_back(q, g, back, world.goal, world.objects), g, None
    world.objects = [updated if o.uid == updated.uid else o for o in world.objects]
    return new, run, q, g, back
