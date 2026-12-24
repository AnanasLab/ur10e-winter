"""Read existing local Sorbonne Game 6 sessions. Never contacts a device."""

import sys
from pathlib import Path
import numpy as np
from .station import Station, DELAYS


def sessions():
    code = Path.home() / "sorbonne-sim/results/game6-20261212/code"
    sys.path.insert(0, str(code))
    try:
        from source6 import src, runs, domain, stamps, jl, names
    finally:
        sys.path.pop(0)
    for movie, run in zip(src, runs):
        events = jl(run / "events.jsonl")
        z = domain(movie)
        packets = [e for e in events if e["event"] == "telemetry"]
        clock0 = packets[0]["us"]
        enc = np.array([(e["us"] - clock0) * 1e-6 for e in packets])
        receipt = np.array([e["time"] - z for e in packets])
        scale, offset = np.polyfit(enc, receipt, 1)
        times = scale * enc + offset
        jaw = sorted(
            (
                (e["us"] - clock0) * scale * 1e-6 + offset
                if "us" in e
                else e["time"] - z,
                e["POS"],
            )
            for e in events
            if "POS" in e
        )
        yield movie, names, stamps(movie)[0], packets, times, jaw


def recorded(camera="wrist", duration=5.0):
    """Yield synchronized samples for a moving interval in each archive.

    Use the original video receipt times, including repeated frames. Restrict
    evaluation to exposures bracketed by the available telemetry.
    """
    import cv2 as cv

    for movie, names, arrivals, packets, times, jaw in sessions():
        # Select a moving interval with dense telemetry, inside the actual
        # recording. Some runs have an arm initialization before video start.
        moving = np.array([max(abs(np.asarray(p["v"]))) > 0.05 for p in packets])
        starts = times[
            moving & (times > max(arrivals[camera][0], jaw[0][0]) + DELAYS[camera])
        ]
        ns = np.searchsorted(times, starts + duration) - np.searchsorted(times, starts)
        start = starts[np.argmax(ns)]
        cap = cv.VideoCapture(str(movie / (names[camera] + ".mp4")))
        station = Station(camera=camera)
        i = j = 0
        stamps = arrivals[camera]
        first = int(np.searchsorted(stamps, start))
        cap.set(cv.CAP_PROP_POS_FRAMES, first)
        try:
            for stamp in stamps[first:]:
                if stamp > start + duration:
                    break
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError("Missing video frame")
                while i < len(times) and times[i] <= stamp:
                    station.telemetry(times[i], packets[i])
                    i += 1
                while j < len(jaw) and jaw[j][0] <= stamp:
                    station.gripper({"POS": jaw[j][1]})
                    j += 1
                if j and station.image(bgr[:, :, ::-1], stamp):
                    yield movie.name, station, station.observe(stamp)
        finally:
            cap.release()
