from sorbonne_control import Env
from sorbonne_control.tasks import make
from sorbonne_control.runner import episode
from pathlib import Path
from sorbonne_control.isolated import Isolated
import sys
from PIL import Image

if __name__ == "__main__":
    root = Path(sys.argv[1])
    with Env() as e:
        for t, n in [("ornaments", 10), ("snowmen", 5)]:
            w = make(t, 0, count=n, extra=3)
            result = episode(
                e,
                Path("examples/observe.py"),
                root / t,
                task=w,
                limit=2,
                save_frames=True,
                worker_class=Isolated,
            )
            print(t, result, flush=True)
            assert result["status"] == "finished" and result["score"] == 0
