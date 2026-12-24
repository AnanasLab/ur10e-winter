"""Physics-only starts for the competition profile. Also usable on local MuJoCo."""

from sorbonne_control.gifts import Gifts
from sorbonne_control import Env
from sorbonne_control.runner import encode
from sorbonne_control.layout import INV
import sys
import numpy as np


def run(backend, n):
    with Env(engine=backend, quality="off") as env:
        for i in range(n):
            task = Gifts(seed=i)
            ss = task.props()
            env.reset(ss)
            task.attach(env)
            result = task.finish(env)
            max_mm = max(
                1e3
                * np.linalg.norm(
                    env.scene.truth["objects"][s["name"]]["pose"][:3, 3]
                    - s["pose"][:3, 3]
                )
                for s in ss
            )
            print(
                encode(dict(**result, drift_mm=round(max_mm, 3), catalog=task.catalog)),
                flush=True,
            )
            assert (
                result["status"] == "finished"
                and result["score"] == 0
                and result["maximum"] == 7
                and max_mm < 3
            ), (i, max_mm)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
