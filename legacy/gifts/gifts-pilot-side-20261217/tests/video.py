"""Exercise all four video writers without opening any hardware."""
from pathlib import Path
import tempfile
import time
import sys
from types import SimpleNamespace
import cv2 as cv
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stand.sensors import Frames
from stand.video import Recording, FPS
from station import Session, folder_observation, FIXTURES


def check(interrupt):
    images, _, _ = folder_observation(FIXTURES / "ring")
    assert len(images) == 4
    rig = SimpleNamespace(pending={}, rings={}, feeds={})
    for i, (k, rgb) in enumerate(images.items()):
        rig.rings[k] = Frames(rgb.shape[1::-1])
        rig.feeds[k] = SimpleNamespace(i=i)
    source = {k: np.ascontiguousarray((im[::-1, ::-1] if i < 2 else im)[:, :, ::-1])
              for i, (k, im) in enumerate(images.items())}
    with tempfile.TemporaryDirectory() as tmp:
        job = Session(Path(tmp) / "job")
        try:
            with Recording(job, rig) as rec:
                for tick in range(34):
                    for k, buf in rig.rings.items():
                        buf.push(time.monotonic(), source[k])
                    time.sleep(max(0, rec.start + (tick + 1) / FPS - time.monotonic()))
                if interrupt:
                    raise KeyboardInterrupt
        except KeyboardInterrupt:
            assert interrupt
        assert len(rec.stats) == 4
        for k, stats in rec.stats.items():
            assert "error" not in stats and stats["frames"] >= 34, stats
            cap = cv.VideoCapture(str(rec.path / (k + ".mp4")))
            count = 0
            while True:
                ok, im = cap.read()
                if not ok:
                    break
                if count == 10:
                    assert im.shape == images[k].shape
                    assert cv.absdiff(im[:, :, ::-1], images[k]).mean() < 12
                count += 1
            cap.release()
            assert count == stats["frames"] == len((rec.path / (k + ".csv")).read_text().splitlines()) - 1
        print("PASS", "interrupt" if interrupt else "normal")


if __name__ == "__main__":
    check(False)
    check(True)
