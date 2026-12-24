"""Check the 500 Hz judge without a renderer. Emulate idealized contact reports."""

from sorbonne_control.tasks import make
from sorbonne_control.winter_layout import table_pose
from sorbonne.model import objects, Config
from probe import assembled
from types import SimpleNamespace as NS
from scipy.spatial.transform import Rotation
from copy import deepcopy
import numpy as np


def contact(a, b):
    return dict(a=a, b=b, normal_N=1)


def run(mode):
    w = make(mode, 0, count=3)
    s = objects(Config(), dict(objects=assembled(w.props(), 0)))
    contacts = [contact("noel" + str(i), "ball" + str(i)) for i in range(3)]
    if mode == "snowmen":
        contacts = [
            contact(a, b)
            for i in "012"
            for a, b in [
                ("base" + i, "body" + i),
                ("head" + i, "body" + i),
                ("working_surface", "base" + i),
            ]
        ]
    truth = dict(objects=s, contacts=contacts)
    env = NS(
        scene=NS(specs=s, truth=truth), controller=NS(frames={"finger": None}), tick=0
    )
    w.attach(env)
    assert len(w.active) == 3
    key = "ball0" if mode == "ornaments" else "head0"
    if mode == "ornaments":
        # Contact report wins over pose, other support, and duplicate points.
        swing = deepcopy(truth)
        swing["objects"]["ball0"]["pose"][:3, :3] = Rotation.from_euler("x", .6).as_matrix()
        swing["contacts"] += [contact("finger", key), contact(key, "ball1"),
                              contact("finger", "noel0"), contact(key, "noel0")]
        w.substep(swing)
        assert len(w.active) == 3
        missing = dict(truth, contacts=contacts[1:])
        w.substep(missing)
        assert key not in w.active
        w.substep(swing)
        env.stop = lambda: None
        env.advance = lambda n: w.substep(swing)
        r = w.finish(env)
        assert r["score"] == 3 and r["score_time_s"] == .006 and r["outcome"] == "partial"
        print("ornaments contact only OK")
        return
    w.substep(dict(truth, contacts=contacts + [contact("head1", key),contact("finger", key)]))
    assert len(w.active) == 3
    w.substep(truth)
    assert len(w.active) == 3
    fallen = deepcopy(truth)
    fallen["objects"][key]["pose"][2, 3] += 0.02
    w.substep(fallen)
    assert len(w.active) == 2
    w.substep(truth)
    env.tick = 1
    env.stop = lambda: None
    if mode == "snowmen":
        s["head1"]["pose"][:3, :3] = (
            s["head1"]["pose"][:3, :3] @ Rotation.from_euler("z", 1.0).as_matrix()
        )

    def step(n):
        for i in range(n * 4):
            w.substep(fallen if i == 470 else truth)

    env.advance = step
    r = w.finish(env)
    assert r["score"] == 2 and r["score_time_s"] == 0
    if mode == "snowmen":
        assert r["alignment_fraction"] == 0.5
    print(mode, "OK")


for m in ("ornaments", "snowmen"):
    run(m)


def test_star():
    for status in ("finished", "time_limit", "timeout", "policy_error: test"):
        w = make("ornaments", 17, count=3)
        w.specs[-1] = assembled(deepcopy(w.props()), 0)[-1]
        s = objects(Config(), dict(objects=w.props()))
        contacts = [contact("leader", "star")]
        truth = dict(objects=s, contacts=contacts)
        env = NS(scene=NS(specs=s, truth=truth), controller=NS(frames={"finger": None}),
                 tick=0, stop=lambda: None)
        w.attach(env)
        assert "star" in w.active
        assert "star" not in w.judge(dict(truth, contacts=contacts+[contact("finger", "star")]))
        assert w.reasons["star"] == ["robot_contact"]
        assert "star" in w.judge(dict(truth, contacts=contacts+[contact("fir", "star")]))
        missing = dict(truth, contacts=[contact("fir","star")])
        assert "star" not in w.judge(missing)
        # On the packed PhysX path only the necessary objects are available.
        pose = np.eye(4)
        pairs = {("leader", "star")}
        states = {"star": dict(pose=pose)}
        for height in (.410, .473, .532):
            pose[2,3] = height
            for angle in (0., 12., 19.99, 20., 20.01, 90., 180.):
                pose[:3,:3] = Rotation.from_euler("y", angle, degrees=True).as_matrix()
                assert ("star" in w.judge(dict(objects=states, active_pairs=pairs))) == (angle <= 20), angle
        assert w.reasons["star"] == ["star_tilt"]
        w.substep(missing)
        w.substep(truth)
        assert w.active["star"][1] == 2
        held = dict(truth, contacts=contacts+[contact("star", "finger")])
        tilted = dict(objects=states, active_pairs=pairs)
        # One transient violation during the existing final hold suffices.
        for violation in (None, missing, held, tilted):
            w.freeze = None
            def advance(n):
                assert n == 250
                for i in range(4*n):
                    w.substep(violation if i == 100 and violation is not None else truth)
            env.advance = advance
            r = w.finish(env, status)
            assert r["maximum"] == 6 and r["status"] == status
            assert r["score"] == (3 if violation is None else 0)
            assert r["score_time_s"] == (.004 if violation is None else 420)
    print("star: varying height, 20 degree boundary, robot, lost support, clock OK")


test_star()
