"""Acquire and partition external albedo images. No stand photos are read here."""

import argparse
import collections
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

import cv2 as cv
import numpy as np

# Oxford DTD v1.0.1, original archive checksum from torchvision.datasets.DTD.
DTD = "https://thor.robots.ox.ac.uk/dtd/dtd-r1.0.1.tar.gz"
AMBIENT = (
    "https://huggingface.co/datasets/dream-textures/textures-color-1k/"
    "resolve/main/data/train-00000-of-00001-5049fdc57d654dc7.parquet"
)
HELD = {"chequered", "cracked", "frilly", "swirly", "zigzagged"}
SEED = 6172903


def source(root, filename, url, algorithm, check, fetch):
    path = root / filename
    if fetch:
        subprocess.run(
            ["curl", "-fSL", "--retry", "4", "--connect-timeout", "45", "-C", "-", url, "-o", str(path)],
            check=True,
        )
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    if h.hexdigest() != check:
        raise ValueError(f"Checksum mismatch in {path}, check download")
    print(filename, h.hexdigest(), flush=True)
    return path


def oxford(root, fetch):
    path = source(root, "dtd-r1.0.1.tar.gz", DTD, "md5", "fff73e5086ae6bdbea199a49dfb8a4c1", fetch)
    with tarfile.open(path) as tar:
        # Only regular files at names from the three checked manifests.
        names = {}
        gen = np.random.default_rng(SEED)
        for part in ("train", "val", "test"):
            classes = collections.defaultdict(list)
            rows = tar.extractfile("dtd/labels/" + part + "1.txt").read().decode().splitlines()
            for n in rows:
                category, filename = n.split("/")
                if category in ("", ".", "..") or not filename.lower().endswith(".jpg"):
                    raise ValueError(n)
                classes[category].append(n)
            if len(classes) != 47 or not HELD.issubset(classes):
                raise ValueError(sorted(classes))
            for category, seq in sorted(classes.items()):
                if len(seq) != 40:
                    raise ValueError(category)
                gen.shuffle(seq)
                for i, name in enumerate(seq):
                    # Five categories are never used to train or select checkpoints.
                    fold = (
                        "novel"
                        if category in HELD
                        else "test"
                        if part == "test"
                        else ("dev" if part == "val" and i < 10 else "train")
                    )
                    names[name] = (fold, category)
        if len(names) != 5640:
            raise ValueError("Unexpected number of unique DTD paths")
    # One streaming pass in archive order instead of thousands of seeks.
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            name = member.name.removeprefix("dtd/images/")
            if name in names and member.isfile():
                fold, category = names.pop(name)
                yield fold, category, "dtd/" + name, archive.extractfile(member).read()
        if names:
            raise ValueError(f"{len(names)} DTD members not found")


def ambient(root, fetch):
    import pyarrow.parquet as pq

    path = source(
        root,
        "ambient.parquet",
        AMBIENT,
        "sha256",
        "a42fa73e3fa8bff4ce2051edb92d85f847e05edd46572f9711c6cb40be9fc951",
        fetch,
    )
    table = pq.read_table(path)
    for i, item in enumerate(table["image"]):
        data = item.as_py()["bytes"]
        # This pinned parquet has one stored 404 JSON response at row 1024.
        if i == 1024 and data.startswith(b"{") and json.loads(data).get("code") == "not_found":
            print("Excluded a stored error instead of an image, row", i)
            continue
        suffix = ".png" if data[:4] == b"\x89PNG" else ".jpg"
        yield "ambient", "ambientCG", "ambient/%05d" % i + suffix, data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--only", choices=["dtd", "ambient"])
    args = p.parse_args()
    root = args.root
    root.mkdir(exist_ok=True, parents=True)
    cv.setNumThreads(1)
    # Prefer unseen splits on duplicates. Compare both files and decoded pixels.
    seen = set()
    total = collections.Counter()
    rows = []
    for key, generator in [("ambient", ambient), ("dtd", oxford)]:
        if args.only and key != args.only:
            continue
        for fold, category, name, data in generator(root, args.fetch):
            pic = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
            if pic is None:
                raise ValueError(name)
            item = dict(
                split=fold,
                category=category,
                file=name,
                sha256=hashlib.sha256(data).hexdigest(),
                pixels=hashlib.sha256(pic.tobytes()).hexdigest(),
            )
            dest = root / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(data)
            rows.append(item)
    rows.sort(key=lambda x: (["ambient", "novel", "test", "dev", "train"].index(x["split"]), x["file"]))
    removed, keep = [], []
    for row in rows:
        if row["pixels"] in seen:
            removed.append(row["file"])
            continue
        seen.add(row["pixels"])
        total[row["split"]] += 1
        keep.append(row)
    dest = root / ("manifest" + (("-" + args.only) if args.only else "") + ".json")
    dest.write_text(
        json.dumps(
            dict(counts=total, held_classes=sorted(HELD), seed=SEED, dropped=removed, rows=keep), indent=1
        )
        + "\n"
    )
    print(dest, total, "duplicates removed", len(removed))


if __name__ == "__main__":
    main()
