"""Use the same Env, full-size calibrated RGB and home pose as the participant."""

from pathlib import Path
import json, sys
from PIL import Image
from sorbonne import CAMERAS
from sorbonne.model import RIG
from sorbonne_control import Env
from sorbonne_control.gifts import Gifts


def views(dst, seeds):
    dst.mkdir(exist_ok=False, parents=True)
    with Env(engine="isaac", quality="rtx-speed", views=CAMERAS) as env:
        for seed in seeds:
            task = Gifts(seed=seed)
            env.reset(task.props())
            env.capture_enabled = False
            env.advance(125)
            for _ in range(4):
                rgb = env.scene.capture(
                    env.controller.frames, env.scene.truth["objects"]
                )
            r = env.scene.renderer
            assert (
                r.bgmode == "hybrid"
                and r.background_active
                and r.color.enabled
                and r.stream.h.splat_count
            )
            assert set(env.scene.specs) <= set(r.stream.h.mask.names)
            assert set(rgb) == set(CAMERAS)
            for name, a in rgb.items():
                w, h = RIG[name]["size"]
                assert a.shape == (h, w, 3) and not a.flags.writeable
                Image.fromarray(a).save(dst / f"{seed:03}-{task.mode}-{name}.png")
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        goal=task.mode,
                        catalog=task.catalog,
                        cameras=list(rgb),
                        background=r.bgmode,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    views(Path(sys.argv[1]), [int(k) for k in sys.argv[2:]] or [0, 1, 6, 7])
