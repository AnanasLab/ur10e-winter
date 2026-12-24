from pathlib import Path
import sys
from sorbonne_control import Env
from sorbonne_control.tasks import make
from PIL import Image
from probe import assembled

if __name__ == "__main__":
    with Env() as e:
        path = Path(sys.argv[1])
        for mode, n in [("ornaments", 10), ("snowmen", 5)]:
            if len(sys.argv) > 2 and sys.argv[2] != mode:
                continue
            for ready in (False, True):
                w = make(mode, int(sys.argv[3]) if len(sys.argv) > 3 else 0, count=n, extra=3)
                if ready:
                    assembled(w.specs)
                obs = e.reset(w.props())
                w.attach(e)
                label = mode + ("_placed" if ready else "")
                out = path / label
                out.mkdir(parents=True, exist_ok=True)
                for k, v in obs["images"].items():
                    Image.fromarray(v).save(
                        out / (k + ".jpg"), quality=94, subsampling=0
                    )
                print(label, sum(w.points[k] for k in w.active), w.reasons, flush=True)
                e.scene.monitor = None
