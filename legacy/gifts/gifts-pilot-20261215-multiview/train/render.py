"""Offline labelled exposures from Twin. No labels are provided to the pilot."""

from pathlib import Path
import json, time, argparse, cv2, numpy as np
from types import SimpleNamespace
from sorbonne.model import Config, Q0, CAMERAS, objects, last, fk, cameras
from sorbonne.render import Renderer
from sorbonne_control.layout import generate, pose, FLOOR, polygons, disjoint, target_gap, INV
from sorbonne.festive import outline


def plain_materials(items, seed):
    """Diagnostic renderer with a second shading model and no printed patterns."""
    rng = np.random.default_rng(seed + 301412)
    for s in items:
        if s["form"] == "tree":
            color = rng.uniform([0.012, 0.09, 0.023], [0.062, 0.33, 0.085])
        elif s["form"] == "ring":
            color = np.array([0.84, 0.012, 0.021])
        else:
            # Draw an independent diffuse reflectance for each 3-D object.
            color = rng.uniform(0.16, 0.94, 3) ** 2
        s["color"] = color.tolist()


def relocate(items, rng):
    goal = items[-1]
    c = (INV @ goal["pose"])[:2, 3]
    used = []
    for s in items[:-1]:
        for _ in range(1000):
            a = (*rng.uniform(FLOOR[:2], FLOOR[2:]), rng.uniform(-np.pi, np.pi))
            ps = polygons(s, a)
            if (
                target_gap(s, a, c) < 0.001
                or any((p.min(0) < FLOOR[:2]).any() or (p.max(0) > FLOOR[2:]).any() for p in ps)
                or any(not disjoint(p, q) for p in ps for q in used)
            ):
                continue
            s["pose"] = pose(*a[:2], s["size"][2] / 2 + 0.00015, a[2])
            used.extend(ps)
            break


def render(args):
    out = Path(args.path)
    out.mkdir(exist_ok=True, parents=True)
    cfg = Config(
        engine="mujoco" if args.raster else "isaac",
        quality="fast" if args.raster else "rtx-speed",
        hz=125,
        physics_hz=500,
        cameras=CAMERAS,
        background="hybrid",
        led=False,
        camera_profile=True,
    )
    r = Renderer(SimpleNamespace(cfg=cfg, quality=cfg.quality, led=False))
    begin = time.monotonic()
    try:
        for seed in range(args.start, args.start + args.scenes):
            if (out / f"{seed}-{args.poses - 1}.json").exists():
                continue
            items = generate(seed=seed)
            if args.raster:
                plain_materials(items, seed)
            rng = np.random.default_rng(seed + 120000)
            specs = objects(cfg, {"objects": items})
            r.reset(specs)
            for j in range(args.poses):
                if j:
                    relocate(items, rng)
                basename = out / f"{seed}-{j}"
                q = Q0.copy()
                if j % 4 in (2, 3):
                    q += rng.normal(0, [0.052, 0.032, 0.026, 0.022, 0.024, 0.07])
                links = last(fk(q, float(rng.integers(0, 255)) if j else 255))
                st = {x["name"]: dict(pose=x["pose"]) for x in items}
                for _ in range(3 if not j else 2):
                    _, rgb, _ = r.capture(links, cameras(links), st)
                labels = []
                for s in items:
                    P = INV @ s["pose"]
                    poly = None
                    if s["form"] not in ("ring", "tree"):
                        poly = outline(s["form"], tuple(s["size"])) @ P[:2, :2].T + P[:2, 3]
                    labels.append(
                        dict(
                            form=s["form"],
                            xyz=P[:3, 3],
                            yaw=float(np.arctan2(P[1, 0], P[0, 0])),
                            size=s["size"],
                            poly=poly,
                        )
                    )
                if args.variant and items[-1]["form"] == "tree":
                    from sorbonne.appearance import label_mesh

                    mesh = label_mesh(specs["tree"])
                    P = INV @ items[-1]["pose"]
                    labels[-1]["triangles"] = np.round(mesh @ P[:3, :3].T + P[:3, 3], 5)
                for k, img in rgb.items():
                    if not cv2.imwrite(
                        str(basename) + "-" + k + ".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 96]
                    ):
                        raise OSError("imwrite")
                basename.with_suffix(".json").write_text(
                    json.dumps(dict(q=q, items=labels), default=lambda v: v.tolist())
                )
            print(seed, j + 1, round(time.monotonic() - begin, 2), flush=True)
    finally:
        r.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--start", type=int, default=20000)
    p.add_argument("--scenes", type=int, default=64)
    p.add_argument("--poses", type=int, default=10)
    p.add_argument("--variant", action="store_true")
    p.add_argument(
        "--raster",
        action="store_true",
        help="Additional evaluation with unprinted diffuse materials and a different renderer",
    )
    render(p.parse_args())
