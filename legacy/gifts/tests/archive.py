from collections import Counter
import numpy as np
from sorbonne_control.archive import recorded
from sorbonne_control.participant import Participant
from sorbonne_control.station import DELAYS

if __name__ == "__main__":
    count = Counter()
    diffs = []
    with Participant("examples/transfer.py") as p:
        for name, station, obs in recorded():
            cmd, elapsed = p.decide(obs, 1.0)
            station.set_target(**cmd)
            assert station.executor is None
            assert obs["image"].shape == (720, 1280, 3) and np.std(obs["image"]) > 1
            assert abs(obs["image_age"] - DELAYS["wrist"]) < 1e-5
            diffs.append(max(abs(obs["q_image"] - obs["q"])))
            count[name] += 1
    print(count, "q difference", max(diffs), flush=True)
    assert len(count) == 3 and min(count.values()) > 20 and max(diffs) > 0.001
