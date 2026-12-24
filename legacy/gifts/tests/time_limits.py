"""Exercise public Python defaults, overrides and the independent decision budget."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from sorbonne_control import Env
from sorbonne_control.environment import ticks
from sorbonne_control.gifts import Gifts
from sorbonne_control.runner import episode


def main():
    assert ticks(Gifts.DEFAULT_LIMIT_S) == 52_500
    with TemporaryDirectory() as tmp, Env(engine="mujoco", quality="off") as env:
        for seed, mode in enumerate(("ring", "tree")):
            root = Path(tmp) / mode
            result = episode(env, "examples/finish.py", root, task=Gifts(seed=seed))
            meta = json.loads((root / "manifest.json").read_text())
            assert meta["limit_s"] == 420 and meta["timeout_s"] == 0.25
            assert result["mode"] == mode and result["status"] == "finished"
            print(mode, meta["limit_s"], result["status"])

        root = Path(tmp) / "override"
        result = episode(env, "examples/hold.py", root, task=Gifts(), limit=0.08)
        assert result["stop_tick"] == 10 and result["status"] == "time_limit"
        assert env.tick == 10 + 250
        print("override", result["execution_s"], result["status"])

        root = Path(tmp) / "transfer"
        episode(env, "examples/hold.py", root)
        meta = json.loads((root / "manifest.json").read_text())
        assert meta["limit_s"] == 12 and env.tick == ticks(12)
        print("transfer", meta["limit_s"])


if __name__ == "__main__":
    main()
