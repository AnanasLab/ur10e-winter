"""Repeat the ring demo through both Isaac physics paths with live grasp feedback."""
from pathlib import Path
from runpy import run_path
import json

from sorbonne_control import Env
from sorbonne_control.environment import plan
from sorbonne_control.tasks import make
from sorbonne_control.layout import INV


def play(env, fast):
    demo = run_path(str(Path(__file__).with_name("pad_gift.py")))
    policy = demo["policy"]
    descents = [demo["steps"][i] for i in (1, 5)]
    task = make("ring", 0, demo=True)
    env.scene.fast_physics = fast
    obs = env.reset(task.props())
    task.attach(env)
    assert env.scene._profile() == ("ring" if fast else None)
    contact_ticks, heights = [], []

    def record(e):
        pose = e.scene.truth["objects"]["gift4"]["pose"]
        heights.append(float((INV @ pose)[2, 3]))
        if e.scene.pinched:
            contact_ticks.append(e.tick)

    env.on_tick = record
    for _ in range(400):
        command = policy(obs)
        if isinstance(command, dict):
            assert command["finish"]
            break
        # Both descents need room to brake above the table. Preserve the
        # measured finger position, including the stall width on placement.
        if descents and command is descents[0]:
            env.cancel()
            env.path = plan(env.controller, [(1., *command)], hold_jaw=True)
            env.advance(len(env.path))
            obs = env.observe()
            descents.pop(0)
        else:
            obs = env.step(*command)
        assert not env.blocked, (env.tick, env.controller.why)
    else:
        raise TimeoutError("demo did not finish")
    result = task.finish(env)
    env.on_tick = None
    assert task.elapsed == 4 * env.tick
    print(json.dumps(dict(fast=fast, ticks=env.tick, pinch_ticks=len(contact_ticks),
                          lift_mm=1000 * (max(heights) - heights[0]), result=result)), flush=True)
    assert contact_ticks and not env.scene.pinched
    assert max(heights) - heights[0] > .05 and result["counted"] == ["gift4"]
    return contact_ticks, heights, result


if __name__ == "__main__":
    with Env(quality="off") as env:
        before = play(env, False)
        after = play(env, True)
        assert before == after
        print("identical contact ticks, gift heights and scores")
