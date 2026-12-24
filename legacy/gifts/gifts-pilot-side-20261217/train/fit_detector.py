"""Train a metric multi-view detector with separate shape, z, size and symmetry-aware yaw heads.

Inputs are projected outputs of the RGB model. Exact geometry occurs only on the target side.
"""

import argparse, copy, json, math, sys, time, warnings
from pathlib import Path
import numpy as np
import cv2 as cv
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from box_volume import W, H, STEP, XY0, SHAPE
from fit import layers


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.read = nn.Sequential(nn.Conv2d(128, 48, 1, bias=False), nn.BatchNorm2d(48), nn.ReLU())
        self.a = layers(48, 40)
        self.b = layers(40, 64)
        self.c = layers(64, 80)
        self.d = layers(80, 128)
        self.mid = layers(128, 128)
        self.uc = layers(128 + 80, 80)
        self.ub = layers(80 + 64, 64)
        self.ua = layers(64 + 40, 48)
        self.heat = nn.Sequential(nn.Conv2d(48, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 2, 1))
        self.pose = nn.Sequential(nn.Conv2d(48, 48, 3, padding=1), nn.ReLU(), nn.Conv2d(48, 9, 1))
        self.mask = nn.Conv2d(48, 1, 1)
        nn.init.constant_(self.heat[-1].bias[0], -3.0)

    def forward(self, x):
        def up(x, y):
            return torch.cat([F.interpolate(x, scale_factor=2.0, mode="nearest"), y], 1)

        a = self.a(self.read(x))
        b = self.b(F.max_pool2d(a, 2))
        c = self.c(F.max_pool2d(b, 2))
        d = self.d(F.max_pool2d(c, 2))
        u = self.mid(d) + d
        v = self.uc(up(u, c))
        w = self.ub(up(v, b))
        y = self.ua(up(w, a))
        return torch.cat([self.heat(y), self.pose(y), self.mask(y)], 1)


class Cache:
    """Draw a new random spatial crop and camera perturbations for every step."""

    def __init__(self, a, gen):
        self.r = gen
        self.device = "cuda"
        self.shards = []
        self.all = []
        self.limit = a.limit
        for spec in a.mix:
            weight, d = spec.split(":", 1)
            paths = sorted(Path(d).glob("*-*.json"))
            if not paths:
                raise FileNotFoundError(d)
            self.shards.append((float(weight), len(self.all), len(paths)))
            self.all.extend(paths)
        self.all = [str(p) for p in self.all]
        total = sum(w for w, _, _ in self.shards)
        self.amount = [min(n, max(1, int(self.limit * w / total))) for w, k, n in self.shards]
        self.capacity = sum(self.amount)
        self.a = a
        self.vol = torch.empty((self.capacity, 128, H, W), device=self.device, dtype=torch.uint8)
        self.gt = torch.zeros((self.capacity, 16, 7), device=self.device)
        self.prob = torch.tensor([w / total for w, _, _ in self.shards], device=self.device)
        self.starts = torch.tensor(np.cumsum([0] + self.amount[:-1]), device=self.device)
        self.lengths = torch.tensor(self.amount, device=self.device)
        self.origin = torch.tensor(XY0, device=self.device, dtype=torch.float32)
        s = a.patch
        q = torch.arange(s, device=self.device, dtype=torch.float32) - (s - 1.0) * 0.5
        self.xy = torch.stack(torch.meshgrid(q, q, indexing="xy"), -1) * STEP
        self.phi = torch.tensor([STEP * W * 0.5, STEP * H * 0.5], device=self.device)
        self.bias = torch.tensor([111.0, 0.0], device=self.device).view(1, 1, 1, 2, 1, 1)
        print("pool", self.shards, self.amount, "GPU resident", self.capacity, flush=True)
        self.refill()

    def refill(self):
        start = time.monotonic()
        paths = []
        for (_, k, n), m in zip(self.shards, self.amount):
            paths.extend(Path(self.all[i + k]) for i in self.r.choice(n, m, replace=False))
        # Copy in bounded blocks. Other applications need CPU memory during rendering.
        for j in range(0, self.capacity, 24):
            batch = paths[j : j + 24]
            v = np.empty((len(batch), 128, H, W), "u1")
            g = np.zeros((len(batch), 16, 7), "f")
            for i, p in enumerate(batch):
                m = np.fromfile(p.with_suffix(".bin"), np.uint8).reshape(SHAPE)
                v[i] = m.transpose(0, 1, 4, 2, 3).reshape(128, H, W)
                gt = json.loads(p.read_text())
                if gt:
                    g[i, : len(gt)] = gt
            self.vol[j : j + len(v)].copy_(torch.from_numpy(v))
            self.gt[j : j + len(g)].copy_(torch.from_numpy(g))
        print("loaded", len(paths), round(time.monotonic() - start, 2), flush=True)

    def batch(self):
        b = self.a.batch
        s = self.a.patch

        def u(*shape):
            return torch.rand((b, *shape), device=self.device)

        group = torch.multinomial(self.prob, b, replacement=True)
        idx = self.starts[group] + (u() * self.lengths[group]).long()
        raw = self.vol.index_select(0, idx)
        gt = self.gt.index_select(0, idx)
        keep = gt[:, :, 2] > 0.001
        n = keep.sum(dim=1)
        center = (u() * n).long()
        chosen = gt[torch.arange(b, device=self.device), center, :2]
        orig = torch.where(
            (u(1) < 0.86) & (n[:, None] > 0), chosen + (u(2) - 0.5) * 0.165, (u(2) - 0.5) * self.phi * 1.84
        )
        a = (u() - 0.5) * 2 * math.pi
        ca, sa = torch.cos(a), torch.sin(a)
        flip = torch.where(u() < 0.5, -1.0, 1.0)
        rot = torch.stack((ca, sa, -sa * flip, ca * flip), 1).view(b, 2, 2)
        grid = (self.xy.view(1, -1, 2) @ rot).reshape(b, s, s, 2) + orig[:, None, None, :]
        # Some cameras can be missing or shifted. Keep at least a stereo pair.
        shift = (u(4, 1, 1, 2) - 0.5) * u(1, 1, 1, 1).square() * self.a.shift
        grid = (grid[:, None, :, :, :] + shift) / self.phi
        pick = u(4).argsort(dim=1)
        chance = u(1)
        avail = 4 - (chance < 0.32).long() - (chance < 0.13).long()
        mask = (pick < avail).view(b, 4, 1, 1, 1, 1)
        vol = F.grid_sample(
            raw.reshape(b * 4, 32, H, W).float(),
            grid.reshape(b * 4, s, s, 2),
            align_corners=False,
            mode="bilinear",
        ).view(b, 4, 16, 2, s, s)
        vol = (vol * mask - self.bias) * (1.0 / 144.0)
        if self.a.shuffle:
            vol = vol[torch.arange(b, device=self.device)[:, None], u(4).argsort(dim=1)]
        x = vol.reshape(b, 128, s, s).contiguous(memory_format=torch.channels_last)
        xy = (gt[:, :, :2] - orig[:, None, :]) @ rot.transpose(1, 2)
        center = xy[:, :, None, None, :] - self.xy
        d2 = center.square().sum(-1) + (~keep[:, :, None, None]).float() * 10.0
        nearest, ii = d2.min(1)
        sel = torch.arange(b, device=self.device)[:, None, None]
        delta = center[
            sel, ii, torch.arange(s, device=self.device)[None, :, None], torch.arange(s, device=self.device)
        ]
        l, w, z, yaw, rect = gt[sel, ii, 2:].unbind(-1)
        yaw = (yaw - a[:, None, None]) * flip[:, None, None]
        l, w = l.clamp_min(0.012), w.clamp_min(0.012)
        strength = ((l - w) / l * 4).clamp(0.18, 1.0)
        vec = torch.stack(
            [
                delta[..., 0] / 0.015,
                delta[..., 1] / 0.015,
                (z - 0.060) / 0.040,
                torch.log(l / 0.096),
                torch.log(w / 0.067),
                torch.cos(yaw * 4),
                torch.sin(yaw * 4),
                torch.cos(yaw * 2) * strength,
                torch.sin(yaw * 2) * strength,
            ],
            1,
        )
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        dl = (delta[..., 0] * cy + delta[..., 1] * sy).abs()
        dw = (-delta[..., 0] * sy + delta[..., 1] * cy).abs()
        mask = (dl < l * 0.5) & (dw < w * 0.5) & (nearest < 0.050)
        heat = torch.exp(-0.5 * nearest / (0.0063**2))
        weight = torch.exp(-0.5 * nearest / (0.0095**2))
        return x, (heat, rect, vec, mask.float(), weight)


def loss_fn(y, targets):
    heat, rect, vec, mask, w = targets
    z = y.float()
    p = z[:, 0].sigmoid()
    focal = F.binary_cross_entropy_with_logits(z[:, 0], heat, reduction="none") * (p - heat).square()
    mass = w.sum().clamp_min(1)
    cls = focal.sum() / mass
    kind = (F.binary_cross_entropy_with_logits(z[:, 1], rect, reduction="none") * w).sum() / mass
    cover = F.binary_cross_entropy_with_logits(z[:, 11], mask)
    err = F.smooth_l1_loss(z[:, 2:11], vec, reduction="none", beta=0.095)
    pos = (err[:, :3] * w[:, None]).sum() / mass
    size = (err[:, 3:5] * w[:, None]).sum() / mass
    angle = (err[:, 5:] * (w * rect)[:, None]).sum() / mass
    terms = torch.stack([cls, kind, cover, pos, size, angle])
    return 13 * cls + 0.39 * kind + 0.66 * cover + 0.73 * pos + 1.36 * size + 0.23 * angle, terms.detach()


def export(model, out, step):
    net = copy.deepcopy(model).cpu().float().eval()
    x = torch.randn(1, 128, H, W)
    torch.save(dict(state=net.state_dict(), step=step), out / "weights.pt")
    path = out / "detector.tmp.onnx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            net,
            x,
            str(path),
            opset_version=14,
            input_names=["volume"],
            output_names=["boxes"],
            dynamo=False,
        )
    dnn = cv.dnn.readNetFromONNX(str(path))
    dnn.setInput(x.numpy())
    actual = dnn.forward()
    np.testing.assert_allclose(net(x).detach().numpy(), actual, rtol=0.001, atol=0.0005)
    path.replace(out / "detector.onnx")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init", type=Path)
    ap.add_argument("--limit", type=int, default=1600)
    ap.add_argument("--patch", type=int, default=88)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--save", type=int, default=4000)
    ap.add_argument("--reload", type=int, default=3500)
    ap.add_argument("--lr", type=float, default=0.0022)
    ap.add_argument("--shift", type=float, default=0.004)
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--seed", type=int, default=78231)
    a = ap.parse_args()
    print(a)
    a.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    train = Cache(a, np.random.default_rng(a.seed))
    (a.out / "manifest.json").write_text(json.dumps(dict(config=vars(a), sources=train.all), default=str))
    net = Detector()
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True)["state"])
    net = net.to(device="cuda", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, a.steps, pct_start=0.094, div_factor=9)
    start = time.monotonic()
    avg = None
    for step in range(1, a.steps + 1):
        if step > 1 and (step - 1) % a.reload == 0 and len(train.all) > train.capacity:
            train.refill()
        x, y = train.batch()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(x)
        loss, terms = loss_fn(pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        sched.step()
        avg = terms if avg is None else avg.lerp_(terms, 0.025)
        if step < 3 or step % 100 == 0:
            print(
                step,
                round(time.monotonic() - start, 2),
                round(loss.item(), 4),
                avg.cpu().numpy().round(4),
                flush=True,
            )
        if step == a.steps or step % a.save == 0 or step == 1000:
            export(net, a.out, step)
            if step != a.steps:
                (a.out / f"detector-{step}.onnx").write_bytes((a.out / "detector.onnx").read_bytes())
    print("done", a.steps)


if __name__ == "__main__":
    main()
