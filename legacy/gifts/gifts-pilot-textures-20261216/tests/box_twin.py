"""Paired simulation-only trials on new boxes. The unmodified Gifts evaluator owns scoring."""

import argparse
import json
from pathlib import Path
import sys, socket
from unittest.mock import patch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sources", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("seeds", type=int, nargs="+")
    p.add_argument("--code", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--split", choices=["dev", "test", "novel", "ambient", "print", "plain"], required=True)
    p.add_argument("--backend", choices=["fast", "rtx"], default="fast")
    p.add_argument("--frames", action="store_true")
    p.add_argument("--measure", action="store_true")
    p.add_argument("--light", action="store_true")
    p.add_argument("--px", type=float, default=0.0)
    p.add_argument("--rotate-drop", action="store_true")
    p.add_argument("--missing", choices=["wrist", "shoulder_down", "left", "right"])
    p.add_argument("--moves", type=int, default=0)
    p.add_argument("--seconds", type=float, default=420.0)
    p.add_argument("--count", type=int, default=7)
    p.add_argument("--speed", type=float, default=22.0)
    a = p.parse_args()
    sys.path.insert(0, str(a.code.resolve() / "tests"))
    import stand_twin as twin

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
    from sorbonne import paper_uv  # noqa: F401
    from sorbonne_control import gifts as scoring
    from random_boxes import objects, place, label
    from wrapping import Library

    a.engine = "mujoco"
    a.follow = True
    a.fixture = False
    a.raster = a.backend == "fast"
    # The archived adapter injects simulated joint and finger interfaces. There
    # is never a connection to the real robot, even when the stand is available.
    socket.create_connection = twin.no_controller
    quality = "fast" if a.raster else "rtx-speed"
    library = Library(a.sources, a.out / "atlases", a.split)
    with twin.Env(engine=a.engine, quality=quality) as env:
        for seed in a.seeds:
            items = objects(seed, library, "transfer", a.count)
            place(items, seed, 0, "transfer")
            scene = label(items)
            (a.out / f"scene-{seed}.json").write_text(json.dumps(scene, default=lambda x: x.tolist()))
            # Only substitute the prop generator for this diagnostic. All
            # contact checks, dynamics, stopping rules and final settling run
            # in the stock implementation. The policy sees only RGB and proprioception.
            with patch.object(scoring, "generate", return_value=items):
                twin.run(env, a, seed)


if __name__ == "__main__":
    main()
