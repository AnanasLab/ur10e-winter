"""Sorbonne Gifts entry point. Executed in a fresh process per episode."""

import os
from pilot import Pilot

pilot = Pilot(
    journal=os.environ.get("GIFTS_TRACE"),
    moves=int(os.environ.get("GIFTS_MOVES", "0")),
    limit=float(os.environ.get("GIFTS_BUDGET", "420")),
)


def policy(obs):
    return pilot.tick(obs)
