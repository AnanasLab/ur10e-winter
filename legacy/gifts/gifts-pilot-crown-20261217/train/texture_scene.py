"""Make an isolated rendering tree. The canonical scene and evaluator stay read-only."""

import argparse, shutil
from pathlib import Path


def replace(p, old, new):
    txt = p.read_text()
    if txt.count(old) != 1:
        raise ValueError(f"Unsupported renderer signature in {p}: {old}")
    p.write_text(txt.replace(old, new))


def build(src, dst, fir=False, stand=False):
    if src == dst:
        raise ValueError("Use a separate, new rendering directory")
    dst.mkdir(exist_ok=False, parents=True)
    for f in src.iterdir():
        if f.name == "sorbonne":
            shutil.copytree(f, dst / f.name, ignore=shutil.ignore_patterns("__pycache__"))
        elif f.name != "logs":
            (dst / f.name).symlink_to(f.resolve())
    folder = dst / "sorbonne"
    for n in ["appearance.py", "paper_uv.py"]:
        shutil.copyfile(Path(__file__).with_name(n), folder / n)
    p = folder / "paper.py"
    replace(
        p,
        "def material(u, path, color, texture=None):",
        "def material(u, path, color, texture=None, surf=None):",
    )
    replace(
        p,
        'p.CreateInput("roughness", F.Float).Set(0.52)',
        'p.CreateInput("roughness", F.Float).Set((surf or {}).get("gloss", 0.52))',
    )
    replace(
        p,
        'p.CreateInput("metallic", F.Float).Set(0.08)',
        'p.CreateInput("metallic", F.Float).Set((surf or {}).get("metal", 0.08))',
    )
    replace(
        p,
        'material(u, root + "/" + name + "Mat", color, tex)',
        'material(u, root + "/" + name + "Mat", color, tex, s["pattern"] if isinstance(s.get("pattern"),dict) else None)',
    )
    with p.open("a") as stream:
        stream.write("""
from .paper_uv import signed_surface
_original = geometry

def geometry(s,mesh,ball):
    return signed_surface(s,mesh,ball,_original)
""")
    replace(
        folder / "visual.py",
        """            from .paper import surface

            m = surface(s)""",
        """            from .paper_uv import raster_records

            yield from raster_records(s)
            continue""",
    )
    replace(
        folder / "gl.py",
        'or (tex and tex not in ("Veneer.png", "ch_display.png"))',
        'or (tex and "/" not in tex and tex not in ("Veneer.png", "ch_display.png")) or (tex and "surround" in tex)',
    )
    if fir or stand:
        # Replace the prop consistently in physics, USD, the RGB preview, and label rendering.
        shutil.copyfile(Path(__file__).with_name("stand_fir.py" if stand else "winter_fir.py"), folder / "winter_fir.py")
        replace(
            folder / "festive.py",
            """        yield hull(extrude(circle(0.04, 48), -COM, CLEARANCE - COM))
        base = np.column_stack([circle(RADIUS), np.full(64, CLEARANCE - COM)])
        yield hull(np.vstack([base, [0, 0, 0.52 - COM]]))""",
            """        from .winter_fir import solids as fir_solids
        yield from fir_solids()""",
        )
        replace(
            p,
            "def draw(u, root, s):",
            """def draw(u, root, s):
    if s["form"] == "tree":
        from .winter_fir import draw as fir_draw
        return fir_draw(u,root)""",
        )
        replace(
            p,
            "def surface(s):",
            """def surface(s):
    if s["form"] == "tree":
        from .winter_fir import surface as fir_surface
        return fir_surface()""",
        )
        replace(
            folder / "paper_uv.py",
            "def raster_records(s):",
            """def raster_records(s):
    if s["form"] == "tree":
        from .winter_fir import raster_records as fir_records
        yield from fir_records(s)
        return""",
        )
    print(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scene", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--fir", action="store_true", help="Use the Winter fir without magnetic fixtures")
    p.add_argument("--stand", action="store_true", help="Sparse stand fir")
    args = p.parse_args()
    build(args.scene.resolve(), args.destination.resolve(), args.fir, args.stand)
