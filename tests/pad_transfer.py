"""Simulated transfer of a 65 mm ornament from the current Winter HOME.

Known geometry is confined to this diagnostic. Use the normal controller and
the usual four PhysX substeps. No changes to limits, contacts or scoring.
"""
import json
import sys
import numpy as np
from examples.motion import solve
from sorbonne.model import RUBBER_PADS
from sorbonne_control import Env
from sorbonne_control.layout import INV
from sorbonne_control.tasks import make


def transfer(env, seed):
    task = make("ornaments", seed, count=3, diameter=65)
    env.reset(task.props())
    task.attach(env)

    def state():
        return env.scene.truth["objects"]["ball1"]["pose"]

    def xyz():
        return (INV @ state())[:3, 3]

    def relative():
        tcp = env.controller.frames["tcp"]
        p = state()
        return tcp[:3, :3].T @ p[:3, 2], tcp[:3, :3].T @ (p[:3, 3]-tcp[:3, 3])

    def pads():
        loads = dict.fromkeys(RUBBER_PADS, 0.)
        for c in env.scene.truth["contacts"]:
            for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                if a == "ball1" and b in loads:
                    loads[b] += c["normal_N"]
        return sorted(loads.values())

    samples = []

    def monitor(_):
        axis, centre = relative()
        u, p = baseline
        deg = np.degrees(np.arctan2(np.linalg.norm(np.cross(axis, u)), axis @ u))
        samples.append((deg, np.linalg.norm(centre-p)*1000, *pads()))

    def move(label, x, y, z, width, opening, yaw=0.):
        q = solve(x, y, z, yaw, width, env.observe()["q"])
        if label == "descend":
            # Use a timed approach to preserve braking clearance at the table.
            env.follow_trajectory([(1., q, opening)])
        else:
            env.set_target(q, opening)
        for n in range(600):
            env.advance()
            obs = env.observe()
            if env.controller.why:
                raise RuntimeError(f"{label} at {env.tick}: {env.controller.why}")
            if (n > 10 and not env.path and np.max(abs(obs["q"]-q)) < .0004
                    and np.max(abs(obs["dq"])) < .005
                    and (abs(obs["gripper_width"]-opening) < .0004
                         or (opening == 0 and env.scene.pinched))):
                break
        else:
            raise TimeoutError(label)
        env.advance(18)
        print(json.dumps(dict(stage=label, tick=env.tick, xyz_mm=(xyz()*1000).round(2).tolist(),
                              load_N=np.round(pads(),3).tolist())), flush=True)

    x, y, z = xyz()
    height = .14
    move("approach", x, y, height, .094, .094)
    x, y = xyz()[:2]
    move("descend", x, y, z+.018, .094, .094)
    move("close", x, y, z+.018, .094, 0.)
    assert min(pads()) > 0, "missing two-sided contact at closure"
    baseline, start = relative(), xyz().copy()
    env.on_tick = monitor
    move("lift", x, y, height, .065, 0.)
    raised = xyz().copy()
    move("carry", x+.10, y, height, .065, 0.)
    held = xyz().copy()
    u, p = baseline
    axis, centre = relative()
    angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(axis, u)), axis @ u))
    env.on_tick = None
    move("release", x+.10, y, height, .094, .094)
    env.advance(125)
    env.scene.monitor = None
    final = xyz()
    a = np.array(samples)
    print(json.dumps(dict(seed=seed, lift_mm=(raised[2]-start[2])*1000,
                          carry_mm=(held[0]-raised[0])*1000, drop_mm=(held[2]-final[2])*1000,
                          transfer_ticks=len(a), max_axis_deg=a[:,0].max(), final_axis_deg=angle,
                          peak_shift_mm=a[:,1].max(), min_pad_N=a[:,2].min(),
                          max_pad_N=a[:,3].max(), released=bool(max(pads())==0))), flush=True)
    # Check that the ball travelled further than its own diameter both
    # vertically and laterally and left the pads after opening.
    assert a[:,0].max() >= angle
    assert raised[2]-start[2] > .065 and held[0]-raised[0] > .065
    assert held[2]-final[2] > .065 and max(pads()) == 0 and a[:,2].min() > 0


if __name__ == "__main__":
    with Env(engine="isaac", quality="off") as env:
        for seed in map(int, sys.argv[1:] or ["0"]):
            transfer(env, seed)
