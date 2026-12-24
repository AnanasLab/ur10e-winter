"""Known-pose stand diagnostic. Servo targets only, no pose edits or attachments."""
import sys
import numpy as np

from socket_access import solve, TABLE, INV, make
from sorbonne_control import Env
from sorbonne.winter import STAR_CENTER, leader_root


def run(e, seed):
    task = make("ornaments", seed, count=10, extra=3)
    e.reset(task.props())
    task.attach(e)

    start = INV @ e.scene.truth["objects"]["star"]["pose"]
    yaw = np.arctan2(start[1,0], start[0,0]) % np.pi
    print("seed",seed,"initial xy",start[:2,3].round(5),"star yaw deg",float(np.degrees(yaw)),flush=True)
    def move(point, width=.064, opening=None, seconds=None):
        q = solve((TABLE @ [*point, 1])[:3], yaw, np.deg2rad(60),
                  width, e.observe()["q"], 1)
        if q is None:
            raise ValueError("IK")
        command = width if opening is None else opening
        if seconds:
            e.follow_trajectory([(seconds, q, command)])
            e.advance(len(e.path))
        else:
            e.set_target(q, command)
        for _ in range(440):
            e.advance()
            obs = e.observe()
            if e.controller.why:
                raise RuntimeError(f"{e.tick} at {point} {e.controller.why}")
            if (np.linalg.norm(obs["q"] - q) < 1.e-4
                    and np.linalg.norm(obs["dq"]) < .001
                    and (e.scene.pinched if command == 0 else abs(obs["gripper_width"] - command) < .0005)):
                break
        else:
            raise TimeoutError(f"{e.tick} at {point}")
        e.advance(5)
        assert not e.blocked and (command or e.scene.pinched)
        star = INV @ e.scene.truth["objects"]["star"]["pose"]
        print(e.tick, "star xyz", star[:3,3].round(4), "up", star[:3,2].round(3),
              "gap", round(e.observe()["gripper_width"], 4),
              [pair for pair in e.scene.contacts if "star" in pair], flush=True)

    p = start[:3,3] + [0, 0, STAR_CENTER]
    sx, sy = p[:2]
    # A rest-to-rest descent retains the braking clearance of the forearm.
    move(p + [0,0,.19], seconds=4.)
    for h in (.08, 0):
        move(p + [0, 0, h])
    move(p, .031, 0)
    move(p + [0, 0, .135], .03, 0)
    x, y, _ = (INV @ np.array(task.props()[0]["pose"]))[:3, 3]
    release = leader_root(task.props()[1]) + STAR_CENTER + .006
    # Clear the long lower branches before moving in from the edge.
    # The final high lift still needs elbow clearance at the side wall.
    move([sx, sy, .47], .03, 0)
    sx *= .6
    # Rise clear of the actual branch before crossing the crown.
    transit = task.props()[1]["size"][2] + STAR_CENTER + .112
    print("target xy",x,y,"transfer z",transit,"release z",release,flush=True)
    for p in [[sx,sy,.47], [sx,sy,.67], [sx,sy,transit],
              [x,y,transit], [x,y,transit-STAR_CENTER], [x,y,release]]:
        move(p, .03, 0)
    move([x,y,release], .03, .073)
    move([x,y,transit], .073)
    report = task.finish(e)
    star = e.scene.truth["objects"]["star"]["pose"]
    print("final tilt deg",float(np.degrees(np.arccos(np.clip(star[2,2],-1,1)))),
          "contacts",sorted(pair for pair in e.scene.contacts if "star" in pair))
    print(seed,report,flush=True)
    assert report["points_by_object"] == {"star": 3}


if __name__ == "__main__":
    with Env(engine=sys.argv[1], quality="off") as env:
        for seed in list(map(int, sys.argv[2:])) or [3,0,1]:
            run(env, seed)
