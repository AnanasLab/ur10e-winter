"""One registry for CLI, submission intake and organizer evaluation."""

from .gifts import Gifts
from .winter import Winter
from sorbonne.winter import COVER_MM

TASKS = {
    "ornaments": "Ёлка с шарами и звездой",
    "snowmen": "Сборка снеговиков",
    "gifts": "Подарки",
    "ring": "Подарки в кольцо",
    "tree": "Подарки под ёлку",
}


def make(
    task,
    seed,
    *,
    count=None,
    density=(90, 340),
    demo=False,
    extra=None,
    diameter=None,
    cover=COVER_MM,
    colored=False,
):
    if task not in TASKS:
        raise ValueError(task)
    if task in ("ornaments", "snowmen"):
        if demo:
            raise ValueError("Demo only for Gifts")
        return Winter(
            task,
            seed,
            count=count,
            extra=extra,
            diameter=diameter,
            cover=cover,
            colored=colored,
        )
    if count is not None and count not in (5, 6, 7):
        raise ValueError("Gifts count 5..7")
    return Gifts(task, seed, density, demo, count)
