"""Two positive scoring fixtures. These target poses never enter generation or policy."""

from sorbonne_control.gifts import Gifts
from sorbonne_control.layout import INV, pose
from sorbonne_control.runner import encode
from sorbonne_control import Env
import sys
import numpy as np

# x/y in centimetres relative to the goal, and base gift if stacked (1-based).
PLACEMENTS = {
    0: [
        (-6.5, 0, 0),
        (0, 10.5, 0),
        (-6.5, 0, 1),
        (-6, -11.8, 0),
        (6.7, 0, 6),
        (6.7, 0, 0),
        (6, -11.8, 0),
    ],
    1: [
        (10.8, 1.5, 5),
        (-10.7, 0, 7),
        (-6, -13.3, 0),
        (6, -12, 0),
        (10.8, 1.5, 0),
        (0, 12.5, 0),
        (-10.7, 0, 0),
    ],
}


def run(engine):
    with Env(engine=engine, quality="off") as env:
        for seed, moves in PLACEMENTS.items():
            task = Gifts(seed=seed)
            ss = task.props()
            center = (INV @ ss[-1]["pose"])[:2, 3]
            for s, (x, y, base) in zip(ss, moves):
                h = s["size"][2] / 2 + 0.00025
                if base:
                    h += ss[base - 1]["size"][2] + 0.00045
                s["pose"] = pose(*(center + [x * 0.01, y * 0.01]), h)
            env.reset(ss)
            task.attach(env)
            report = task.finish(env)
            drift = [
                round(
                    1e3
                    * np.linalg.norm(
                        env.scene.truth["objects"][s["name"]]["pose"][:3, 3]
                        - s["pose"][:3, 3]
                    ),
                    3,
                )
                for s in ss
            ]
            print(encode(dict(**report, drift_mm=drift)), flush=True)
            assert report["score"] == report["maximum"] == 7 and max(drift) < 3


if __name__ == "__main__":
    run(sys.argv[1])
