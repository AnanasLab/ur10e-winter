"""A short output-only RTDE check. No command interfaces."""

from sorbonne_control.readout import rtde
import numpy as np

with rtde() as reader:
    rows = [reader.read() for _ in range(1501)]
print(
    "URControl",
    reader.version,
    "mode",
    rows[-1]["mode"],
    "program running",
    rows[-1]["running"],
    "normal",
    rows[-1]["normal"],
)
for field in ("controller_s", "received_s"):
    ts = np.array([r[field] for r in rows])
    print(
        field,
        "Hz",
        len(np.diff(ts)) / (ts[-1] - ts[0]),
        "dt p50 p99 max ms",
        np.percentile(np.diff(ts) * 1000, [50, 99, 100]),
    )
print("max |dq|", np.max(np.abs([r["v"] for r in rows])))
