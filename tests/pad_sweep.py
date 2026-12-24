"""Build a disposable worker for the fixed-radius comparison. No live overrides."""
from pathlib import Path
import sys

def scratch(path):
    root = Path(__file__).resolve().parents[1] / 'scene'
    scene = Path(path).resolve()
    dst = scene / 'sorbonne'
    dst.mkdir(parents=True,exist_ok=False)
    for p in root.iterdir():
        if p.name not in ('sorbonne', 'logs','__pycache__'):
            (scene/p.name).symlink_to(p)
    for p in (root/'sorbonne').glob('*.py'):
        (dst/p.name).write_bytes(p.read_bytes())
    return dst/'physx.py'

if __name__ == "__main__":
    worker = scratch(sys.argv[1])
    s = worker.read_text().replace('        self.items = specs','''        self.patch, self.stiff, self.damp = specs["ball0"]["winter"]["bench"]
        self.items = specs''')
    s = s.replace('if rubber:', 'if rubber and self.patch:')
    s = s.replace('pads.TORSION_LENGTH_M', 'self.patch*.001').replace('pads.MIN_ARM_M', 'self.patch*.001')
    start = s.index('        rubber = X.PhysxMaterialAPI')
    end = s.index('        for k, gs in STAND.items()',start)
    s = s[:start] + '''        if self.stiff:
            rubber = X.PhysxMaterialAPI(self.pad.GetPrim())
            rubber.CreateCompliantContactStiffnessAttr(self.stiff)
            rubber.CreateCompliantContactDampingAttr(self.damp)
''' + s[end:]
    worker.write_text(s)
    (worker.parents[1]/"PAD_BENCH_ONLY").touch()
