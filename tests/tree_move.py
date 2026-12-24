"""One-box reachability test for a generated Winter tree episode, Isaac only.

Run from the extracted Winter root: ./run tests/tree_move.py
Initial layouts are unmodified. No state writes, motion override or scoring edits.
"""
import json
import numpy as np
from examples.motion import solve
from sorbonne_control import Env
from sorbonne_control.environment import plan
from sorbonne_control.layout import INV
from sorbonne_control.gifts import TREE_SCORE_RADIUS
from sorbonne_control.tasks import make


def exercise(env):
    seed = 3
    task = make("tree", seed)
    item = "gift7"
    spec = next(s for s in task.props() if s["name"] == item)
    pos = INV @ spec["pose"]
    x, y = pos[:2, 3]
    yaw = (np.arctan2(pos[1, 0], pos[0, 0]) + np.pi/2) % np.pi - np.pi/2
    centre = (INV @ task.props()[-1]["pose"])[:2, 3]
    radial = np.deg2rad(157.)
    outward = np.array([np.cos(radial), np.sin(radial)])
    width = spec["size"][0]
    opening = width + .030
    grip = .057
    top = .153

    env.reset(task.props())
    task.attach(env)
    poses = []
    touch = set()

    def trace(e):
        ob = e.scene.truth["objects"]
        rel = np.linalg.solve(ob["tree"]["pose"], ob[item]["pose"])
        poses.append((*(INV @ ob[item]["pose"])[:3, 3], np.linalg.norm(rel[:2, 3])))
        touch.update(b if a == "tree" else a for a,b in e.scene.contacts if "tree" in (a,b))

    env.on_tick = trace

    def move(name, xy, h, angle, jaw, seconds=None, tilt=0.):
        target = solve(*xy, h, angle, opening if jaw != "hold" else width, env.observe()["q"], tilt=tilt)
        if seconds:
            env.cancel()
            env.path = plan(env.controller, [(seconds, target, opening)], hold_jaw=True)
            env.advance(len(env.path))
        else:
            env.set_target(target, opening if jaw == "open" else 0.)
            for _ in range(600):
                env.advance()
                obs = env.observe()
                if env.blocked:
                    raise RuntimeError(f"{name}: {env.controller.why}")
                if (np.max(abs(obs["q"]-target)) < .0004 and np.max(abs(obs["dq"])) < .005
                        and (abs(obs["gripper_width"]-opening) < .0004 if jaw=="open" else env.scene.pinched)):
                    break
            else:
                raise TimeoutError(name)
        env.advance(20)
        print(name, env.tick, "x/y/z/r mm", np.round(np.array(poses[-1])*1000, 2),
              "jaw mm", round(1000*env.observe()["gripper_width"],2),
              "tree touched", sorted(touch), flush=True)
        assert not env.blocked and not task.terminal, (env.controller.why, task.fall_at)
        if jaw != "open":
            assert env.scene.pinched, name

    print("tree", seed, item, "size mm", np.array(spec["size"])*1000, "tree xy mm", centre*1000, flush=True)
    move("approach", [x,y], top, yaw, "open")
    move("descend", [x,y], grip, yaw, "open", 1.)
    move("close", [x,y], grip, yaw, "close")
    move("lift", [x,y], top, yaw, "hold", 1.)
    near = centre + .270*outward
    end = centre + .139*outward
    move("transfer", near, top, radial-np.pi, "hold", 3.)
    move("lower", near, grip, radial-np.pi, "hold", 1.)
    # Tilt away from the crown and withdraw along the inclined tool axis.
    drop, tilt = .074, .30
    away = end - [(top-drop)*np.tan(tilt), 0.]
    move("insert", end, drop, radial-np.pi, "hold", 1.4, tilt)
    move("release", end, drop, radial-np.pi, "open", tilt=tilt)
    move("withdraw", away, top, radial-np.pi, "open", 1., tilt)
    move("retreat", near, top, radial-np.pi, "open", 1.)
    result = task.finish(env)
    env.on_tick = None
    h = np.array(poses)
    result.update(item=item, initial_radius_mm=1000*h[0,3], final_radius_mm=1000*h[-1,3],
                  peak_lift_mm=1000*(h[:,2].max()-h[0,2]), tree_contacts=sorted(touch))
    print(json.dumps(result), flush=True)
    assert h[0,3]>TREE_SCORE_RADIUS>=h[-1,3] and h[:,2].max()-h[0,2]>spec["size"][2]
    assert result["counted"]==[item] and result["score"]==1


if __name__ == "__main__":
    with Env(engine="isaac", quality="off") as env:
        exercise(env)
