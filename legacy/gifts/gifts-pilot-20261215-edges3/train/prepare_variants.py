"""Prepare a private renderer copy. Never edit the evaluation scene."""

from pathlib import Path
import sys, shutil

src = Path(sys.argv[1]).resolve()
dest = Path(sys.argv[2]).resolve()
dest.mkdir(exist_ok=False, parents=True)
for x in src.iterdir():
    if x.name == "logs":
        continue
    if x.name == "sorbonne":
        shutil.copytree(x, dest / x.name, ignore=shutil.ignore_patterns("__pycache__"), symlinks=False)
    else:
        (dest / x.name).symlink_to(x.resolve())
shutil.copyfile(Path(__file__).with_name("appearance.py"), dest / "sorbonne/appearance.py")
p = dest / "sorbonne/paper.py"
with p.open("a") as f:
    f.write("""

from .appearance import geometry as build_variant
_reference = geometry
def geometry(s, mesh, ball):
    return build_variant(s, mesh, ball, _reference)
""")
print(dest)
