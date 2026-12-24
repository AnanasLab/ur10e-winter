"""Train sub-pixel edge localisation with an explicit occluded state."""

import argparse, copy, json, time, warnings
from pathlib import Path
import numpy as np
import cv2 as cv
import torch
from torch import nn
from torch.nn import functional as F
from fit import layers


class Edges(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = layers(7, 12)
        self.b = layers(12, 20)
        self.c = layers(20, 32)
        self.d = layers(32, 48)
        self.u2 = layers(80, 32)
        self.u1 = layers(52, 20)
        self.u0 = layers(32, 16)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        def up(x, y):
            return torch.cat((F.interpolate(x, scale_factor=2, mode="nearest"), y), 1)

        a = self.a(x)
        b = self.b(F.max_pool2d(a, 2))
        c = self.c(F.max_pool2d(b, 2))
        d = self.d(F.max_pool2d(c, 2))
        z = self.u2(up(d, c))
        z = self.u1(up(z, b))
        return self.out(self.u0(up(z, a)))


class Pool:
    def __init__(self, args):
        self.rng = np.random.default_rng(args.seed)
        self.batch = args.batch
        self.paths = []
        for root in args.sources:
            self.paths += sorted(root.glob("*/*.npz"))
        self.limit = args.limit
        self.x = torch.empty((self.limit, 16, 48, 6), dtype=torch.uint8, device="cuda")
        self.y = torch.empty((self.limit, 16), device="cuda")
        self.coord = (torch.arange(48, device="cuda", dtype=torch.float) - 23.5).view(1, 1, 48, 1)
        self.refill()

    def refill(self):
        idx = 0
        start = time.monotonic()
        for j in self.rng.permutation(len(self.paths)):
            with np.load(self.paths[j]) as d:
                x, y = d["x"], d["y"]
                n = min(len(x), self.limit - idx)
                self.x[idx : idx + n].copy_(torch.from_numpy(x[:n]))
                self.y[idx : idx + n].copy_(torch.from_numpy(y[:n]))
                idx += n
                if idx == self.limit:
                    break
        if not idx:
            raise ValueError("No training profiles")
        self.n = idx
        print("loaded", idx, round(time.monotonic() - start, 2))

    def batch_xy(self):
        b = self.batch

        def u(c=1):
            return torch.rand((b, 1, 1, c), device="cuda")

        ix = torch.randint(0, self.n, (b,), device="cuda")
        x = self.x[ix].float() / 255.0
        y = self.y[ix]
        rgb = x[:, :, :, :3]
        gain = (u(3) * 0.24 + 0.88) * (u() * 0.44 + 0.78)
        rgb = rgb * gain + torch.randn_like(rgb) * u() * 0.026
        gray = rgb.mean(dim=3, keepdim=True)
        rgb = (gray + (rgb - gray) * u() * 1.5).clamp_(0.0, 1.0)
        seg = x[:, :, :, 3:]
        seg = (seg * (u() * 0.35 + 0.82) + u() * 0.12 - 0.06).clamp_(0.0, 1.0)
        rgb = rgb * (u() > 0.055)
        seg = seg * (u() > 0.06)
        inp = torch.cat([rgb * 2.0 - 1.0, seg * 2.0 - 1.0, self.coord.expand(b, 16, 48, 1) / 24.0], 3)
        valid = (y > -100).float()
        d = y[:, :, None] - self.coord[:, :, :, 0]
        w = torch.exp(-0.5 * (d / 0.66).square())
        w = w / (w.sum(2, keepdim=True) + 1.0e-7)
        targets = torch.cat((w, (1 - valid)[:, :, None]), dim=-1)
        return inp.permute(0, 3, 1, 2), targets, y, valid


def export(net, out, step):
    net = copy.deepcopy(net).cpu().float().eval()
    torch.save(dict(state=net.state_dict(), step=step), out / "weights.pt")
    file = out / "edges.new.onnx"
    x = torch.randn(8, 7, 16, 48)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            net,
            x,
            str(file),
            opset_version=14,
            dynamo=False,
            input_names=["strips"],
            output_names=["edges"],
            dynamic_axes={"strips": {0: "n"}, "edges": {0: "n"}},
        )
    dnn = cv.dnn.readNetFromONNX(str(file))
    for batch in (1, 16, 48):
        x = torch.randn(batch, 7, 16, 48)
        dnn.setInput(x.numpy())
        actual = dnn.forward()
        np.testing.assert_allclose(net(x).detach().numpy(), actual, rtol=0.001, atol=0.0006)
    file.replace(out / "edges.onnx")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init", type=Path)
    p.add_argument("--seed", type=int, default=449129)
    p.add_argument("--batch", type=int, default=320)
    p.add_argument("--limit", type=int, default=540000)
    p.add_argument("--steps", type=int, default=14500)
    p.add_argument("--lr", type=float, default=0.0024)
    p.add_argument("--reload", type=int, default=2200)
    a = p.parse_args()
    print(a)
    a.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    torch.manual_seed(a.seed)
    samples = Pool(a)
    (a.out / "manifest.json").write_text(
        json.dumps(dict(parameters=vars(a), shards=samples.paths), default=str)
    )
    net = Edges()
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True)["state"])
    net = net.to(device="cuda", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, a.steps, pct_start=0.062, div_factor=7)
    start = time.monotonic()
    for step in range(1, a.steps + 1):
        if step > 1 and (step - 1) % a.reload == 0:
            samples.refill()
        x, t, d, vis = samples.batch_xy()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = net(x)[:, 0]
        z = torch.cat([y.float(), torch.zeros_like(t[:, :, :1])], dim=-1)
        ce = -(F.log_softmax(z, dim=-1) * t).sum(2).mean()
        loss = ce
        loss.backward()
        opt.step()
        sched.step()
        if step < 3 or step % 150 == 0:
            with torch.no_grad():
                prob = z.softmax(-1)
                peak = prob[:, :, 48] < 0.5
                est = (prob[:, :, :48] * samples.coord[0, 0, :, 0]).sum(2) / (1 - prob[:, :, 48] + 1.0e-5)
                hit = (peak & (vis > 0) & (abs(est - d) <= 1.0)).float().sum() / vis.sum().clamp_min(1)
                bad = (~(vis > 0) & peak).float().mean()
                print(
                    step,
                    round(time.monotonic() - start, 2),
                    round(ce.item(), 4),
                    "within_1mm",
                    round(hit.item(), 4),
                    "spurious",
                    round(bad.item(), 4),
                    flush=True,
                )
        if step in (1000, 4000, 8000, a.steps):
            export(net, a.out, step)
    print("done", a.steps)


if __name__ == "__main__":
    main()
