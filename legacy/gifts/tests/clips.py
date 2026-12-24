"""Make a 15 Hz playback of the most recent real observation. Append the settled snapshot."""

from pathlib import Path
import json, subprocess, sys

base = Path(sys.argv[1])
for case in ("lift", "push", "fall"):
    folder = base / case
    decisions = [
        json.loads(s) for s in (folder / "decisions.jsonl").read_text().splitlines()
    ]
    rows = []
    i = 0
    for f in range(int(decisions[-1]["tick"] * 15 / 125) + 1):
        while i + 1 < len(decisions) and decisions[i + 1]["tick"] <= round(
            f * 125 / 15
        ):
            i += 1
        rows.append(folder / decisions[i]["obs"]["image"])
    rows.extend([folder / "final.png"] * 19)
    out = base / (case + ".mp4")
    with subprocess.Popen(
        [
            "ffmpeg",
            "-threads",
            "2",
            "-v",
            "error",
            "-y",
            "-framerate",
            "15",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-threads",
            "4",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
            str(out),
        ],
        stdin=-1,
    ) as p:
        for file in rows:
            p.stdin.write(file.read_bytes())
        p.stdin.close()
        if p.wait():
            raise RuntimeError(case)
    print(case, len(rows), out.stat().st_size)
