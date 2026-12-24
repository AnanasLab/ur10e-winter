"""Select complete videos by index, using only the official training split.

For C-UDA-1.0 computational use, keep all media and derived images local.
Public dataset card, agreement: https://github.com/google-research-datasets/Objectron.
"""

import argparse
import concurrent.futures as futures
from pathlib import Path
import hashlib
import json
import re
import subprocess
import time

INDEX = "cereal_box"
INDEX_SHA = "e8d7b4bebdd10da291920ce7969e48e18db5f24f4feb6e7a7bc82b60558c30d3"
ROOT = "https://storage.googleapis.com/objectron/"


def download(url, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.is_file():
        tmp = path.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--max-time",
                "175",
                "--connect-timeout",
                "12",
                "-o",
                str(tmp),
                ROOT + url,
            ],
            check=True,
        )
        tmp.replace(path)
    return {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def get_video(t):
    i, item, base = t
    folder = base / item
    marker = folder / "video.json"
    if marker.is_file():
        return json.loads(marker.read_text())
    part = download("annotations/" + item + ".pbdata", folder / "scene.pbdata")
    movie = download("videos/" + item + "/video.MOV", folder / "video.MOV")
    rec = dict(id=i, name=item, label=part, video=movie)
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    tmp.replace(marker)
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--count", type=int, default=180)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    index = a.folder / "cereal_box_index"
    meta = download("v1/index/cereal_box_annotations_train", index)
    if meta["sha256"] != INDEX_SHA:
        raise ValueError("Official index has changed. Inspect splits before re-running.")
    names = index.read_text().strip().splitlines()[: a.count]
    if any(not re.fullmatch(r"cereal_box/batch-\d+/\d+", line) for line in names):
        raise ValueError("unexpected video identifier")
    start = time.monotonic()
    total = 0
    rows = []
    errors = []
    with futures.ThreadPoolExecutor(a.workers) as pool:
        jobs = {pool.submit(get_video, (i, n, a.folder)): n for i, n in enumerate(names)}
        for f in futures.as_completed(jobs):
            try:
                record = f.result()
                rows.append(record)
                total += record["video"]["bytes"]
                print(
                    len(rows),
                    record["id"],
                    record["name"],
                    round(total / 1e6),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            except Exception as e:
                errors.append(jobs[f])
                print("failed", jobs[f], str(e), flush=True)
    (a.folder / "download.json").write_text(
        json.dumps(
            dict(source=ROOT, index=meta, failed=errors, records=sorted(rows, key=lambda z: z["id"]))
        )
    )
    print("done", len(rows), "of", len(names), "failed", len(errors))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
