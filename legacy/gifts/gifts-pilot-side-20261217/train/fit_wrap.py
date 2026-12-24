"""Warm-start the production segmenter on mixed, instance-balanced RGB crops."""

from pathlib import Path
import argparse, hashlib, json, random, time
import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F
from fit import Segment, export


def write_manifest(a):
    sources = []
    for source in a.mix:
        rate, root = source.split(":", 1)
        frames = []
        for stem in sorted(Path(root).glob("*-*.json")):
            if "atlases" in stem.parts:
                continue
            expect = [stem.stem + "-" + k for k in ("left", "right", "shoulder_down", "wrist")]
            for name in expect:
                if (stem.parent / (name + "-mask.png")).exists() and (
                    stem.parent / (name + ".jpg")
                ).exists():
                    frames.append(name)
        if not frames:
            raise FileNotFoundError(root)
        print(root, len(frames), rate, flush=True)
        sources.append(dict(root=root, frames=frames, rate=float(rate)))
    return sources


class Crop:
    def __init__(self, sources, n, balance, background):
        self.items = sources
        self.weights = np.cumsum(np.array([s["rate"] for s in sources], float))
        self.weights /= self.weights[-1]
        self.r = None
        self.n = n
        self.balance = balance
        self.background = background

    def __len__(self):
        return 100000000

    def __getitem__(self, index):
        if self.r is None:
            cv.setNumThreads(1)
            self.r = np.random.default_rng(torch.initial_seed())
        r = self.r
        n = self.n
        src = self.items[np.searchsorted(self.weights, r.random())]
        frames = src["frames"]
        path = src["root"] + "/" + frames[r.integers(len(frames))]
        m = cv.imread(path + "-mask.png", cv.IMREAD_GRAYSCALE)
        rgb = cv.imread(path + ".jpg")
        h, w = m.shape
        u, v = r.integers(w), r.integers(h)
        if r.random() < 1.0 - self.background:
            ids = m[::4, ::4]
            z = ids > 0
            if r.random() < self.balance:
                # Pick an instance uniformly. Include even the smallest visible lids.
                present = np.flatnonzero(np.bincount(ids.ravel(), minlength=101)[1:25] > 3) + 1
                if len(present):
                    k = r.choice(present)
                    z = ids == k
                    if r.random() < 0.28:
                        z |= ids == k + 30
            y, x = np.nonzero(z)
            if len(x):
                j = r.integers(len(x))
                u, v = 4 * x[j], 4 * y[j]
        scale = r.uniform(0.53, 1.24)
        if r.random() < 0.15:
            scale = r.uniform(0.39, 1.55)
        rot = r.uniform(-180, 180) if r.random() < 0.61 else r.normal(0, 6)
        mat = cv.getRotationMatrix2D((float(u), float(v)), float(rot), scale)
        mat[:, 2] += n * 0.5 + r.uniform(-0.3, 0.3, 2) * n - [u, v]
        if r.random() < 0.5:
            mat[0] *= -1
            mat[0, 2] += n - 1
        rgb = cv.warpAffine(rgb, mat, (n, n), borderMode=cv.BORDER_REFLECT_101)
        m = cv.warpAffine(m, mat, (n, n), flags=cv.INTER_NEAREST, borderMode=cv.BORDER_REFLECT_101)
        if r.random() < 0.36:
            field = cv.resize(
                r.uniform(0.61, 1.35, (2, 2)).astype("f"), (n, n), interpolation=cv.INTER_CUBIC
            )
            rgb = np.uint8(np.clip(rgb * field[:, :, None], 0, 255))
        if r.random() < 0.38:
            lut = (np.arange(256) / 255) ** r.uniform(0.63, 1.68)
            rgb = cv.LUT(rgb, np.uint8(lut * 255))
        if r.random() < 0.23:
            rgb = cv.GaussianBlur(rgb, (5, 5), r.uniform(0.38, 1.39))
        if r.random() < 0.18:
            ok, b = cv.imencode(".jpg", rgb, [cv.IMWRITE_JPEG_QUALITY, int(r.integers(38, 92))])
            rgb = cv.imdecode(b, cv.IMREAD_COLOR)
        if r.random() < 0.11:
            pts = cv.boxPoints(
                (
                    (float(r.uniform(0, n)), float(r.uniform(0, n))),
                    (float(r.uniform(20, 170)), float(r.uniform(8, 55))),
                    float(r.uniform(0, 180)),
                )
            )
            cv.fillConvexPoly(rgb, pts.astype("i"), tuple(r.integers(5, 245, 3).tolist()))
            cv.fillConvexPoly(m, pts.astype("i"), 0)
        top = (m > 0) & (m < 25)
        ids = m * top
        kernel = np.ones((7, 7), np.uint8)
        core = (cv.erode(ids, kernel) == cv.dilate(ids, kernel)) & top
        border = cv.erode(ids, None) != cv.dilate(ids, None)
        masks = np.stack([top, core, (m > 30) & (m < 55), m == 100, border], -1)
        return rgb, masks.astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mix", action="append", default=[])
    p.add_argument("--manifest", type=Path)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--steps", type=int, default=16000)
    p.add_argument("--lr", type=float, default=0.00082)
    p.add_argument("--seed", type=int, default=121610)
    p.add_argument("--balance", type=float, default=0.72)
    p.add_argument("--background", type=float, default=0.06)
    p.add_argument("--save", type=int, default=4000)
    a = p.parse_args()
    print(a, flush=True)
    torch.set_num_threads(1)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    sources = json.loads(a.manifest.read_text())["sources"] if a.manifest else write_manifest(a)
    info = dict(
        parameters=vars(a), init_sha256=hashlib.sha256(a.init.read_bytes()).hexdigest(), sources=sources
    )
    (a.out / "manifest.json").write_text(json.dumps(info, default=str))
    data = Crop(sources, a.n, a.balance, a.background)
    batches = iter(
        torch.utils.data.DataLoader(
            data, batch_size=a.batch, num_workers=a.workers, pin_memory=True, prefetch_factor=2
        )
    )
    net = Segment()
    net.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True)["state"])
    net = net.to(device="cuda", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, a.steps, pct_start=0.075, div_factor=6)
    start = time.monotonic()
    wt = torch.tensor([1.15, 0.6, 0.82, 0.74, 0.57], device="cuda").view(1, 5, 1, 1)
    pos = torch.tensor([1.88, 2.0, 2.0, 1.25, 3.1], device="cuda").view(1, 5, 1, 1)
    ema = None
    dims = (0, 2, 3)
    for step in range(1, a.steps + 1):
        x, y = next(batches)
        x = x.cuda(non_blocking=True).float() / 255
        y = y.cuda(non_blocking=True).float().permute(0, 3, 1, 2)

        def u(c=1):
            return torch.rand((len(x), 1, 1, c), device="cuda")

        x = x * (u(3) * 0.35 + 0.825) * (u() * 0.50 + 0.75) + u(3) * 0.13 - 0.065
        gray = x.mean(3, keepdim=True)
        x = gray + (x - gray) * (u() ** 0.6 * 1.55)
        if random.random() < 0.13:
            x = x[:, :, :, [2, 1, 0]]
        x = (x + torch.randn_like(x) * u() * 0.029).clamp(0, 1)
        x = (x * 2 - 1).permute(0, 3, 1, 2)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(x)
            bce = F.binary_cross_entropy_with_logits(logits, y, weight=wt, pos_weight=pos)
        pred = logits.float().sigmoid()
        dice = (2 * (pred * y).sum(dims) + 1) / (pred.sum(dims) + y.sum(dims) + 1)
        loss = bce + 0.76 * (1 - dice).mean()
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            ema = dice.detach().clone() if ema is None else ema.lerp_(dice.detach(), 0.036)
        if step <= 2 or step % 100 == 0:
            print(
                step,
                round(time.monotonic() - start, 2),
                round(loss.item(), 4),
                ema.cpu().numpy().round(4),
                flush=True,
            )
        if step == a.steps or step % a.save == 0 or step == 1000:
            export(net, a.out, step)
            if step != a.steps:
                (a.out / f"seg-{step}.onnx").write_bytes((a.out / "seg.onnx").read_bytes())
    print("completed", a.steps, flush=True)


if __name__ == "__main__":
    main()
