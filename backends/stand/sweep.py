"""Conservative collision checks for independent joint and aperture timing."""
import ctypes as ct
import subprocess
import sys
from pathlib import Path
import numpy as np
from sorbonne_control.control import MAX, MIN, vector

def load():
    folder = Path(__file__).resolve().parent
    library = folder / 'aperture.so'
    sources = (folder/'sweep.cpp',folder.parents[1]/'sorbonne_control/guard.cpp')
    if not library.exists() or any(p.stat().st_mtime > library.stat().st_mtime for p in sources):
        subprocess.run(["bash",str(folder/"compile.sh"),sys.executable],check=True)
    fn = ct.CDLL(str(library)).aperture
    fn.argtypes = [ct.c_void_p]*3 + [ct.c_double]*4
    fn.restype = ct.c_int
    return fn


class Envelope:
    def __init__(self, guard):
        self.guard = guard
        self.check = load()
        self.interval = None

    def plan_arm(self, build):
        """Try independent finger motion first, then the actual fixed aperture."""
        self.interval = (MIN[6], MAX[6])
        try:
            return build()
        except (ValueError, RuntimeError):
            self.interval = None
            return build()

    def path(self, x, y):
        g = self.guard
        if self.interval is None:
            return g.path(x, y)
        x, y = vector(x), vector(y)
        lo, hi = self.interval
        if not (g.t and MIN[6] <= lo <= hi <= MAX[6]) or np.any(
            (x < MIN-1e-10) | (x > MAX+1e-10) | (y < MIN-1e-10) | (y > MAX+1e-10)
        ):
            return 'limit'
        ok = self.check(g.t,x.ctypes.data,y.ctypes.data,lo,hi,g.stand_margin,g.self_margin)
        return '' if ok else 'Arm / finger sweep blocked or unresolved'

    def __getattr__(self, key):
        return getattr(self.guard,key)
