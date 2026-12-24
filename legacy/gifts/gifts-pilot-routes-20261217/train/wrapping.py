"""Generate object-space unfolding maps. Textures are used by USD/EGL before lighting."""

import json
from pathlib import Path
import cv2 as cv
import numpy as np


def colour(r, plain=False):
    u = r.random()
    if u < 0.22:
        return (int(r.uniform(12, 246)),) * 3
    if u < 0.34:
        return tuple(int(t) for t in (r.uniform(45, 154), r.uniform(90, 179), r.uniform(130, 213)))
    return tuple(map(int, r.integers(5, 252, 3)))


def artwork(canvas, r, *, dense=False):
    """Variable motifs, print runs, text and label borders. Never derived from the stand."""
    n = canvas.shape[0]
    size = int(r.integers(39, 170))
    choices = ["+", "*", "o", "@", "%", "&", "X", "01", "A", "7", "M"]
    sign = choices[int(r.integers(len(choices)))]
    kind = int(r.integers(6))
    ink = colour(r)
    if kind == 5:
        for _ in range(int(r.integers(12, 60))):
            origin = tuple(r.integers(0, n, 2).tolist())
            axes = tuple(r.integers(6, 85, 2).tolist())
            cv.ellipse(canvas, origin, axes, float(r.uniform(0, 180)), 0, 360, colour(r), -1, cv.LINE_AA)
    else:
        thick = max(1, int(size * r.uniform(0.025, 0.19)))
        if kind == 1:
            cv.line(canvas, (0, 0), (n, n), ink, thick, cv.LINE_AA)
        step = int(r.integers(0, size // 2 + 1))
        for j, y in enumerate(range(0, n + size, size)):
            if kind == 1:
                cv.line(canvas, (0, y), (n, n + y), ink, thick, cv.LINE_AA)
                cv.line(canvas, (y, 0), (n + y, n), ink, thick, cv.LINE_AA)
                continue
            for x in range(-size + (j % 2) * step, n + size, size):
                if kind in (0, 4):
                    cv.putText(
                        canvas,
                        sign,
                        (x, y),
                        cv.FONT_HERSHEY_DUPLEX,
                        size * 0.016,
                        ink,
                        max(1, thick // 2),
                        cv.LINE_AA,
                    )
                elif kind == 2:
                    cv.circle(canvas, (x, y), size // 4, ink, -1 if dense else thick, cv.LINE_AA)
                elif kind == 3:
                    a = size // 3
                    cv.fillConvexPoly(
                        canvas, np.array([[x, y - a], [x + a, y], [x, y + a], [x - a, y]]), ink, cv.LINE_AA
                    )


def imprint(canvas, r):
    n = len(canvas)
    x, y = map(int, r.uniform(0.28, 0.7, 2) * n)
    w, h = int(n * r.uniform(0.10, 0.30)), int(n * r.uniform(0.05, 0.18))
    ink = colour(r)
    bg = (245, 243, 240) if sum(ink) < 450 else (27, 27, 27)
    cv.rectangle(canvas, (x - w, y - h), (x + w, y + h), bg, -1)
    if r.random() < 0.76:
        cv.rectangle(canvas, (x - w + 4, y - h + 4), (x + w - 4, y + h - 4), ink, int(r.integers(2, 7)))
    text = "".join(r.choice(list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-."), int(r.integers(2, 8))))
    face = int(r.choice([cv.FONT_HERSHEY_SIMPLEX, cv.FONT_HERSHEY_SCRIPT_SIMPLEX, cv.FONT_HERSHEY_DUPLEX]))
    thick = int(r.integers(1, 6))
    scale = min(h / 20, (w - 5) * 1.67 / cv.getTextSize(text, face, 1.0, thick)[0][0])
    (a, b), _ = cv.getTextSize(text, face, scale, thick)
    cv.putText(canvas, text, (x - a // 2, y + b // 2), face, scale, ink, thick, cv.LINE_AA)


class Library:
    def __init__(self, root, cache, split, panels=0):
        self.root = Path(root)
        self.cache = Path(cache).resolve()
        self.cache.mkdir(parents=True, exist_ok=True)
        self.split = split
        self.panels = []
        if panels:
            if split != "train":
                raise ValueError("Only use Objectron panels for training")
            photos = self.root.parent / "real"
            self.panels = [
                photos / d["path"]
                for d in json.loads((photos / "manifest.json").read_text())
                if int(Path(d["path"]).name.split("-")[0]) < panels
            ]
        self.seq = []
        if split not in ("print", "plain", "blank"):
            rows = json.loads((self.root / "manifest.json").read_text())["rows"]
            self.seq = [z["file"] for z in rows if z["split"] == split]
            np.random.default_rng(808713).shuffle(self.seq)
            if not self.seq:
                raise ValueError(split)

    def albedo(self, seed, index):
        r = np.random.default_rng([5684, seed, index])
        n = 512
        out = self.cache / f"{self.split}-{seed}-{index}.png"
        # Choose constant diffuse papers, natural materials and independent print styles.
        name = None
        u = r.random()
        if self.split == "plain" or (self.split == "train" and u < 0.13):
            mode = "solid"
        elif self.panels and 0.29 <= u < 0.69:
            mode = "panel"
        elif self.split == "print" or (self.split == "train" and u < 0.29):
            mode = "motifs"
        else:
            mode = self.split
        if mode == "panel":
            panel = self.panels[int(r.integers(len(self.panels)))]
            name = "objectron/" + panel.name
            img = cv.resize(
                np.rot90(cv.imread(str(panel)), int(r.integers(4))), (n, n), interpolation=cv.INTER_CUBIC
            )
        elif mode in ("solid", "motifs"):
            img = np.full((n, n, 3), colour(r), np.uint8)
            if mode == "motifs":
                artwork(img, r, dense=r.random() < 0.5)
        else:
            # Consecutive scene IDs cover the full source pool, with a stride between objects.
            name = self.seq[(seed + index * 433) % len(self.seq)]
            raw = cv.imread(str(self.root / name))
            if raw is None:
                raise OSError(name)
            if self.split == "train" and r.random() < 0.31:
                raw = cv.cvtColor(raw, cv.COLOR_BGR2GRAY)[:, :, None] / 255
                a, b = np.array(colour(r)), np.array(colour(r))
                raw = np.uint8(raw * a + (1 - raw) * b)
            # Sample wrap density independently of camera or image-space size.
            h, w = raw.shape[:2]
            scale = np.exp(r.uniform(np.log(0.50), np.log(3.0))) * min(h, w) / n
            aff = cv.getRotationMatrix2D((0.0, 0.0), r.uniform(-180, 180), scale)
            aff[:, 2] = [w / 2, h / 2] - aff[:, :2] @ [n / 2, n / 2]
            img = cv.warpAffine(
                raw,
                aff,
                (n, n),
                flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                borderMode=cv.BORDER_REFLECT_101,
            )
            if self.split == "train" and r.random() < 0.14:
                artwork(img, r)
        if self.split in ("train", "print"):
            if r.random() < (0.72 if self.split == "print" else 0.32):
                imprint(img, r)
            if r.random() < 0.29:
                # Bands cross fold lines of the flat physical net around the top.
                col = colour(r)
                w = int(n * r.uniform(0.02, 0.115))
                center = int(n * r.uniform(0.4, 0.6))
                cv.line(img, (center, 0), (center, n), col, w)
                if r.random() < 0.69:
                    cv.line(img, (0, center), (n, center), col, w)
        if not cv.imwrite(str(out), img, [cv.IMWRITE_PNG_COMPRESSION, 2]):
            raise OSError(out)
        return dict(
            atlas=str(out),
            source=name,
            material=mode,
            gloss=float(r.uniform(0.19, 0.92)),
            metal=float(r.choice([0.0, 0.0, 0.0, 0.1, 0.37])),
            sides="repeat" if mode == "panel" else str(r.choice(["unfold", "unfold", "repeat", "ink"])),
            shade=((np.array(colour(r))[::-1] / 255.0) ** 2.2).tolist(),
        )
