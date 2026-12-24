"""Populate a clean installation from the local Twin. Never modify a shared file."""
from pathlib import Path
import sys,hashlib,shutil
def check(p,h):
    if hashlib.file_digest(p.open('rb'),'sha256').hexdigest()!=h:
        raise ValueError(f'Asset drift: {p}')
root=Path(__file__).resolve().parent
src=Path(sys.argv[1]).resolve()
for row in (root/'assets.sha256').read_text().splitlines():
    digest,name=row.split('  ',1)
    target=root/'scene'/name
    if not target.resolve().is_relative_to(root/'scene') or target.is_symlink():raise RuntimeError(name)
    if not target.exists():
        check(src/name,digest)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src/name,target)
    check(target,digest)
print("Twin assets verified")
