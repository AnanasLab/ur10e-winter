"""Train a top/side/boundary segmenter. Export the plain ONNX graph used by OpenCV."""

import argparse, random, time, warnings
from pathlib import Path
import numpy as np
import cv2 as cv
import torch
from torch import nn
import torch.nn.functional as F

cv.setNumThreads(1)
N = 224


def layers(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, 1, 1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(),
        nn.Conv2d(o, o, 3, 1, 1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(),
    )


class Segment(nn.Module):
    def __init__(self):
        super().__init__()
        self.e0 = layers(3, 16)
        self.e1 = layers(16, 24)
        self.e2 = layers(24, 48)
        self.e3 = layers(48, 80)
        self.e4 = layers(80, 112)
        self.d3 = layers(192, 72)
        self.d2 = layers(120, 40)
        self.d1 = layers(64, 24)
        self.d0 = layers(40, 16)
        self.out = nn.Conv2d(16, 5, 1)

    def forward(self, x):
        def up(x, y):
            return torch.cat((F.interpolate(x, scale_factor=2, mode="nearest"), y), 1)

        a = self.e0(x)
        b = self.e1(F.max_pool2d(a, 2))
        c = self.e2(F.max_pool2d(b, 2))
        d = self.e3(F.max_pool2d(c, 2))
        e = self.e4(F.max_pool2d(d, 2))
        y = self.d3(up(e, d))
        y = self.d2(up(y, c))
        y = self.d1(up(y, b))
        return self.out(self.d0(up(y, a)))


def color(rng):
    return tuple(int(x) for x in rng.integers(12, 246, 3))


class Samples:
    def __init__(self, root, extra=(), negative=None):
        self.roots = [Path(root), *map(Path, extra)]
        self.negative = sorted(Path(negative).glob("*.jpg")) if negative else []
        self.files = []
        self.rng = None

    def __len__(self):
        return 10000000

    def __getitem__(self, index):
        if self.rng is None:
            self.rng = np.random.default_rng(torch.initial_seed())
        r = self.rng
        if not self.files or r.random() < 0.005:
            self.files = [files for root in self.roots if (files := sorted(root.glob("*-mask.png")))]
        if self.negative and r.random() < 0.045:
            p = self.negative[r.integers(len(self.negative))]
            rgb = cv.imread(str(p))
            m = np.zeros(rgb.shape[:2], np.uint8)
        else:
            files = self.files[r.integers(len(self.files))]
            p = files[r.integers(len(files))]
            wrist = p.with_name("-".join(p.name.split("-", 2)[:2]) + "-wrist-mask.png")
            if r.random() < 0.37 and wrist.is_file():
                p = wrist
            m = cv.imread(str(p), 0)
            rgb = cv.imread(str(p).replace("-mask.png", ".jpg"))
        h, w = m.shape
        if r.random() < 0.91:
            y, x = np.nonzero(m[::6, ::6])
            if len(x):
                j = r.integers(len(x))
                u, v = x[j] * 6, y[j] * 6
            else:
                u, v = w // 2, h // 2
        else:
            u, v = r.integers(w), r.integers(h)
        s = r.uniform(0.56, 1.31)
        aff = cv.getRotationMatrix2D((float(u), float(v)), float(r.uniform(-180, 180)), s)
        aff[:, 2] += N / 2 + r.uniform(-0.31, 0.31, 2) * N - [u, v]
        rgb = cv.warpAffine(rgb, aff, (N, N), borderMode=cv.BORDER_REFLECT_101)
        m = cv.warpAffine(m, aff, (N, N), flags=cv.INTER_NEAREST, borderMode=cv.BORDER_REFLECT_101)
        if r.random() < 0.5:
            rgb = rgb[:, ::-1].copy()
            m = m[:, ::-1].copy()
        r.random()  # Preserve the RNG sequence of the released checkpoint.
        # Simulate vignetting, shaded table regions and variation in camera exposure.
        if r.random() < 0.38:
            field = cv.resize(
                r.uniform(0.53, 1.31, (2, 2)).astype("f"), (N, N), interpolation=cv.INTER_CUBIC
            )
            rgb = (rgb * field[:, :, None]).clip(0, 255).astype("uint8")
        if r.random() < 0.29:
            gamma = r.uniform(0.65, 1.65)
            rgb = cv.LUT(rgb, np.uint8((np.arange(256) / 255) ** gamma * 255))
        if r.random() < 0.25:
            rgb = cv.GaussianBlur(rgb, (5, 5), r.uniform(0.3, 1.25))
        if r.random() < 0.16:
            # partial occlusions, including the hand and borders
            x, y = r.integers(-60, N, 2)
            a, b = r.integers(15, 105, 2)
            cv.rectangle(rgb, (x, y), (x + a, y + b), color(r), -1)
            cv.rectangle(m, (x, y), (x + a, y + b), 0, -1)
        top = (m > 0) & (m < 25)
        ids = m * top
        core = (
            cv.erode(ids, np.ones((7, 7), np.uint8)) == cv.dilate(ids, np.ones((7, 7), np.uint8))
        ) & top
        boundary = cv.erode(ids, None) != cv.dilate(ids, None)
        side = (m > 30) & (m < 55)
        yy = np.stack([top, core, side, m == 100, boundary], 2).astype("uint8")
        return rgb, yy


def export(model, out, step):
    import copy

    w = copy.deepcopy(model).cpu().float().eval()
    path = out / "seg.new.onnx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            w,
            torch.zeros(1, 3, 256, 256),
            str(path),
            opset_version=14,
            input_names=["rgb"],
            output_names=["logits"],
            dynamo=False,
            dynamic_axes={"rgb": {0: "n", 2: "h", 3: "w"}, "logits": {0: "n", 2: "h", 3: "w"}},
        )
    net = cv.dnn.readNetFromONNX(str(path))
    net.setInput(np.zeros((1, 3, 192, 320), "f"))
    assert net.forward().shape == (1, 5, 192, 320)
    path.replace(out / "seg.onnx")
    torch.save(dict(state=w.state_dict(), step=step), out / "weights.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int, default=9000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--resume")
    ap.add_argument("--extra", action="append", default=[])
    ap.add_argument("--negative")
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=312)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    loader = iter(
        torch.utils.data.DataLoader(
            Samples(a.root, a.extra, a.negative),
            batch_size=a.batch,
            num_workers=a.workers,
            pin_memory=True,
        )
    )
    model = Segment()
    if a.resume:
        model.load_state_dict(torch.load(a.resume, map_location="cpu")["state"])
    model = model.to(device="cuda", memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.9 * a.lr, fused=True)
    decay = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=a.lr, total_steps=a.steps, pct_start=0.07, div_factor=5
    )
    st = time.monotonic()
    weights = torch.tensor([1.0, 0.6, 0.8, 0.6, 0.5], device="cuda").view(1, 5, 1, 1)
    pos = torch.tensor([1.9, 2.0, 2.0, 1.2, 3.0], device="cuda").view(1, 5, 1, 1)
    for step in range(1, a.steps + 1):
        x, y = next(loader)
        x = x.cuda(non_blocking=True).float() / 255
        y = y.cuda(non_blocking=True).float().permute(0, 3, 1, 2)

        def uni(c=1):
            return torch.rand((len(x), 1, 1, c), device="cuda")

        x = x * (uni(3) * 0.32 + 0.84) * (uni() * 0.53 + 0.76) + uni(3) * 0.12 - 0.06
        if random.random() < 0.18:
            x = x * 0.14 + x.mean(3, keepdim=True) * 0.86
        if random.random() < 0.3:
            x = x[:, :, :, [2, 1, 0]]
        x = (x + torch.randn_like(x) * uni() * 0.032).clamp(0, 1)
        x = (x * 2 - 1).permute(0, 3, 1, 2)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            bce = F.binary_cross_entropy_with_logits(logits, y, weight=weights, pos_weight=pos)
        p = logits.float().sigmoid()
        dims = (0, 2, 3)
        dice = (2 * (y * p).sum(dims) + 1) / ((y + p).sum(dims) + 1)
        loss = bce + 0.7 * (1 - dice).mean()
        loss.backward()
        optimizer.step()
        decay.step()
        if step % 100 == 0 or step <= 2:
            print(
                step,
                round(time.monotonic() - st, 2),
                round(loss.item(), 4),
                dice.detach().cpu().numpy().round(3),
                flush=True,
            )
        if step in [400, 1000] or step % 2000 == 0 or step == a.steps:
            export(model, a.out, step)


if __name__ == "__main__":
    main()
