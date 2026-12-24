"""Read the wire-compatible subset of Google's Objectron public annotations.

All geometry in this module is for offline training data generation only.
Schema and indexing: https://github.com/google-research-datasets/Objectron
"""

from pathlib import Path
import cv2 as cv
import numpy as np


def proto():
    from google.protobuf.descriptor_pb2 import FileDescriptorProto
    from google.protobuf.descriptor_pool import DescriptorPool
    from google.protobuf.message_factory import GetMessageClass

    p = FileDescriptorProto(name="objectron_subset.proto", syntax="proto3")

    # Only fields needed to identify and rectify the faces of the cuboid.
    def make(cls, *fields):
        m = p.message_type.add(name=cls)
        for tag, name, k in fields:
            seq = k.startswith("*")
            k = k.lstrip("*")
            f = m.field.add(name=name, number=tag, label=3 if seq else 1, type={"f": 2, "i": 5}.get(k, 11))
            if f.type == 11:
                f.type_name = "." + k

    make("Location", (1, "x", "f"), (2, "y", "f"), (3, "z", "f"))
    make("Key", (1, "id", "i"), (2, "point_3d", "Location"), (3, "point_2d", "Location"))
    make("Carton", (1, "object_id", "i"), (2, "keypoints", "*Key"), (3, "visibility", "f"))
    make(
        "Frame",
        (1, "frame_id", "i"),
        (2, "annotations", "*Carton"),
        (5, "plane_center", "*f"),
        (6, "plane_normal", "*f"),
    )
    make("Shot", (2, "frame_annotations", "*Frame"))
    pool = DescriptorPool()
    pool.Add(p)
    return GetMessageClass(pool.FindMessageTypeByName("Shot"))


FACES = np.array([[5, 6, 8, 7], [1, 3, 4, 2], [3, 7, 8, 4], [1, 2, 6, 5], [2, 4, 8, 6], [1, 5, 7, 3]])


def read_points(box):
    if len(box.keypoints) != 9:
        return None, None
    uv = np.array([[k.point_2d.x, k.point_2d.y] for k in box.keypoints])
    xyz = np.array([[k.point_3d.x, k.point_3d.y, k.point_3d.z] for k in box.keypoints])
    return uv, xyz


def visible(xyz):
    centers = xyz[FACES].mean(1)
    outward = centers - xyz[0]
    scale = np.linalg.norm(outward, axis=1) * np.linalg.norm(centers, axis=1)
    return -np.sum(centers * outward, axis=1) / np.maximum(scale, 1.0e-10)


def selection(frames, n):
    candidates = {}
    for j, f in enumerate(frames):
        for idx, b in enumerate(f.annotations):
            uv, xyz = read_points(b)
            if uv is None or not np.isfinite(xyz).all() or not np.isfinite(uv).all():
                continue
            for face, (points, cosine) in enumerate(zip(FACES, visible(xyz))):
                if cosine < 0.47:
                    continue
                quad = uv[points]
                if not ((quad > 0.003) & (quad < 0.997)).all():
                    continue
                area = cv.contourArea(quad.astype("f"))
                lengths = np.linalg.norm(np.diff(np.vstack([quad, quad[:1]]), axis=0), axis=1)
                if area < 0.006 or min(lengths) < 0.026 or not cv.isContourConvex(quad.astype("f")):
                    continue
                score = cosine * np.sqrt(area) * min(1.0, min(lengths) / 0.10)
                key = (idx, face)
                if key not in candidates or score > candidates[key][0]:
                    candidates[key] = (score, j, idx, face)
    return sorted(candidates.values(), reverse=True)[:n]


def rectify(frame, box, face):
    # An inset keeps backgrounds and imperfectly labelled edges out of the panel.
    h, w = frame.shape[:2]
    uv, xyz = read_points(box)
    points = FACES[face]
    p = xyz[points]
    dims = np.array([np.linalg.norm(p[0] - p[1]), np.linalg.norm(p[0] - p[-1])])
    target = np.clip(np.rint(512 * dims / dims.max()), 64, 512).astype("i")
    dst = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], "f")
    corners = uv[points] * [w, h]
    aff = cv.getPerspectiveTransform(corners.astype("f"), ((dst - 0.09) / 0.82 * target).astype("f"))
    return cv.warpPerspective(frame, aff, tuple(target), flags=cv.INTER_CUBIC)


def coarse(frame, annotation):
    # Coarse labels only. The cuboids are fitted by humans on the original videos.
    h, w = frame.shape[:2]
    y = np.zeros((h, w), np.uint8)
    order = []
    for i, b in enumerate(annotation.annotations[:24]):
        uv, xyz = read_points(b)
        if uv is None or not np.isfinite(uv).all() or abs(uv).max() > 30:
            continue
        normal = np.array(annotation.plane_normal)
        if normal.size != 3 or np.linalg.norm(normal) < 0.9:
            continue
        dirs = xyz[FACES].mean(1) - xyz[0]
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1.0e-9)
        cos = dirs @ normal
        if max(cos) < 0.93:
            continue
        top = np.argmax(cos)
        order.append((-np.linalg.norm(xyz[0]), i + 1, uv, xyz, top))
    for _, idx, uv, xyz, top in sorted(order):
        for j, (points, a) in enumerate(zip(FACES, visible(xyz))):
            if a <= 0:
                continue
            quad = np.rint(uv[points] * [w, h]).astype("i")
            cv.fillConvexPoly(y, quad, idx if j == top else 30 + idx)
    return y


def extract(task):
    import json

    folder, out, n = task
    src = json.loads((folder / "video.json").read_text())
    i = src["id"]
    sig = out / f"{i:05d}.json"
    if sig.exists():
        return len(json.loads(sig.read_text())["faces"])
    frames = proto().FromString((folder / "scene.pbdata").read_bytes()).frame_annotations
    can = selection(frames, 7)
    render = set(np.linspace(0, len(frames) - 1, n, dtype=int))
    render.update(u[1] for u in can)
    reader = cv.VideoCapture(str(folder / "video.MOV"), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2])
    if not reader.isOpened():
        reader = cv.VideoCapture(str(folder / "video.MOV"))
    faces = []
    coarse_masks = []
    last = -1
    for j in sorted(render):
        if j < 0 or j >= len(frames):
            continue
        if j - last > 36:
            reader.set(cv.CAP_PROP_POS_FRAMES, int(j))
        else:
            for _ in range(last + 1, j):
                reader.grab()
        ok, frame = reader.read()
        last = j
        if not ok or frame is None:
            continue
        # The normalized keypoints use the upright smartphone orientation.
        if frame.shape[1] > frame.shape[0]:
            frame = cv.rotate(frame, cv.ROTATE_90_CLOCKWISE)
        sample = frames[j]
        for score, t, idx, f in can:
            if t != j:
                continue
            cut = rectify(frame, sample.annotations[idx], f)
            name = f"panels/{i:05d}-{idx}-{f}.jpg"
            if cv.imwrite(str(out / name), cut, [cv.IMWRITE_JPEG_QUALITY, 95]):
                faces.append(dict(path=name, frame=int(j), object=idx, face=int(f), score=float(score)))
        if n:
            photo = cv.resize(frame, (624, 832), interpolation=cv.INTER_AREA)
            mask = coarse(photo, sample)
            if np.count_nonzero(mask) < 8250 or np.count_nonzero(mask) > 420000:
                continue
            name = f"coarse/{i:05d}-{j}"
            if cv.imwrite(
                str(out / (name + "-wrist.jpg")), photo, [cv.IMWRITE_JPEG_QUALITY, 94]
            ) and cv.imwrite(str(out / (name + "-wrist-mask.png")), mask):
                (out / (name + ".json")).write_text(
                    json.dumps(dict(video=src["name"], frame=int(j), weak=True))
                )
                coarse_masks.append(name)
    reader.release()
    tmp = sig.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(id=i, source=src, faces=faces, coarse=coarse_masks)))
    tmp.replace(sig)
    return len(faces)


def main():
    import argparse, sys, json
    from concurrent.futures import ProcessPoolExecutor

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--extra", type=Path)
    p.add_argument("--frames", type=int, default=4)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--take", type=int)
    a = p.parse_args()
    if a.extra:
        sys.path.insert(0, str(a.extra.resolve()))
    cv.setNumThreads(1)
    (a.out / "panels").mkdir(parents=True, exist_ok=True)
    (a.out / "coarse").mkdir(parents=True, exist_ok=True)
    cases = sorted(
        q.parent
        for q in a.root.glob("cereal_box/batch-*/*/video.json")
        if json.loads(q.read_text())["id"] < (a.take or 10**8)
    )
    print("videos", len(cases), flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for i, n in enumerate(pool.map(extract, [(c, a.out, a.frames) for c in cases])):
            if i % 25 == 0:
                print(i, n, flush=True)
    docs = sorted([json.loads(f.read_text()) for f in a.out.glob("[0-9]*.json")], key=lambda v: v["id"])
    rows = [row for d in docs for row in d["faces"]]
    n = sum(len(d["coarse"]) for d in docs)
    (a.out / "manifest.tmp").write_text(json.dumps(rows))
    (a.out / "manifest.tmp").replace(a.out / "manifest.json")
    print("total", len(docs), "panels", len(rows), "coarse", n, flush=True)


if __name__ == "__main__":
    main()
