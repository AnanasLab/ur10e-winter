from sorbonne_control import Env
from sorbonne_control.layout import generate
from sorbonne import CAMERAS
from PIL import Image
from sorbonne.model import RIG
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
with Env(engine="isaac", quality="rtx-speed", views=CAMERAS) as env:
    for mode in ("tree", "ring"):
        ss = generate(mode, 0, demo=True)
        from fixture import fixture

        tt = fixture(mode, ss)
        print("start", mode, flush=True)
        env.reset(ss)
        for case in ("start", "packed"):
            if case == "packed":
                for s, t in zip(ss, tt):
                    s["pose"] = t
                env.reset(ss)
            env.capture_enabled = False
            env.advance(250)
            for _ in range(5):
                rgb = env.scene.capture(
                    env.controller.frames, env.scene.truth["objects"]
                )
            renderer = env.scene.renderer
            assert renderer.bgmode == "hybrid" and renderer.background_active
            project = renderer.stream.h
            assert set(env.scene.specs) <= set(project.mask.names)
            assert project.va and project.splat_count and renderer.color.enabled
            assert set(rgb) == set(project.active) == set(CAMERAS)
            assert all(project.redraws[k] for k in rgb)
            print(
                json.dumps(
                    dict(
                        mode=mode,
                        case=case,
                        background=renderer.bgmode,
                        camera_profile=renderer.color.enabled,
                        meshes=len(project.va),
                        far=project.splat_count,
                        redraws=project.redraws,
                        foreground=sorted(env.scene.specs),
                        ribbons={
                            k: s["ribbon"]
                            for k, s in env.scene.specs.items()
                            if "ribbon" in s
                        },
                    )
                ),
                flush=True,
            )
            for n, a in rgb.items():
                w, h = RIG[n]["size"]
                assert a.shape == (h, w, 3) and not a.flags.writeable
                Image.fromarray(a).save(out / f"{mode}-{case}-{n}.png")
            print("rendered", case, list(rgb), flush=True)
