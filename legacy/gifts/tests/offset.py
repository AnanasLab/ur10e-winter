"""Diagnostic perturbations of the start, using an unchanged known-layout policy."""

from pathlib import Path
import sys
from sorbonne_control import Env
from sorbonne_control.runner import episode
from sorbonne_control.transfer import Transfer, START, SIDE
from sorbonne import table_pose


class Offset(Transfer):
    def __init__(self, x, y):
        super().__init__()
        self.delta = (x, y)

    def props(self):
        items = super().props()
        x, y = self.delta
        items[0]["pose"] = table_pose(
            START[0] + x * 0.001, START[1] + y * 0.001, SIDE / 2 + 0.0002
        )
        return items


if __name__ == "__main__":
    with Env(engine="isaac", quality="off") as env:
        for i, (dx, dy) in enumerate([(0, 0), (-2, 0), (2, 0), (0, 2), (0, -2)]):
            result = episode(
                env,
                "examples/transfer.py",
                Path(sys.argv[1]) / str(i),
                task=Offset(dx, dy),
                limit=7.0,
            )
            print(
                dx,
                dy,
                result["status"],
                round(result["precision_m"] * 1000, 3),
                round(result["diagnostics"]["lift_m"] * 1000, 2),
                result["unwanted_contacts"],
                flush=True,
            )
