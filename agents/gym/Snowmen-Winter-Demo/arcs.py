import cv2 as cv
import numpy as np
from vision import Patch, KEYS, RAD, Part, bank, unit, support


def arcs(cams, ctr, forms=KEYS):
    # Equal-scale charts allow comparing contrast near predicted silhouette arcs
    # even where a long straight edge masks a portion of the outline.
    edges = []
    axis = []
    sc = []
    rays = []
    dist = []
    for v in cams:
        h, w = v.im.shape[:2]
        uv = v.uv(ctr)
        if (
            np.any(uv < 22)
            or np.any(uv > [w - 22, h - 22])
            or v.r[:, 2] @ (ctr - v.c) < 100
        ):
            continue
        p = Patch(v, ctr)
        sigma = np.clip(1.2 / p.scale, 1.1, 3.8)
        g = cv.GaussianBlur(p.g, (0, 1), sigma)
        grad = -np.gradient(g, axis=1) * sigma
        edges.append(
            np.clip((grad - 1.6) / 8, 0, 1)
            * np.clip((np.roll(g, 5, axis=1) - 106) / 57, 0, 1)
        )
        axis.append(p.dirs @ p.uv)
        sc.append(p.scale)
        rays.append(p.a)
        dist.append(p.dist)
    if len(edges) < 3:
        return []
    axes = np.array(axis, dtype="f")
    dirs = axes[:, ::8, :].reshape(-1, 3)
    s = np.repeat(np.clip(sc, 0.5, 1.4), 20).astype("f")
    E = np.array(
        [
            cv.GaussianBlur(x, (0, 1), 2.3 / np.clip(y, 0.65, 1.5))[::8]
            for x, y in zip(edges, sc)
        ]
    ).reshape(-1, 132)
    # Approximate with tangent support for a coarse offset sweep, then intersect
    # adjacent CAD supporting halfplanes in the local perspective charts.
    y, x = np.mgrid[-16:17:4, -16:17:4]
    off = np.c_[x.ravel(), y.ravel()]
    i = np.arange(len(s))
    dirs = dirs.astype("f")
    coarse = off.astype("f") @ dirs[:, :2].T
    scores = []
    for f in forms:
        n = unit(
            dirs
            - np.repeat(np.asarray(rays) / np.asarray(dist)[:, None], 20, axis=0)
            * RAD[f]
        ).astype("f")
        r, h, prior = bank(f, False)
        ids = np.arange(0, len(r), 2)
        u = (
            support(f, n @ r[ids].astype("f"))
            + (h[ids, None] - ctr[2]).astype("f") * n[:, 2]
            - 0.30 / s
        )
        # First locate centre on a round core. CAD fit then chooses inclination.
        guess = E[
            i, np.rint(2 * (coarse + np.median(u, axis=0))).astype(int).clip(0, 131)
        ].mean(1)
        kk = guess.argsort()[-6:]
        d = off[kk].astype("f")
        a = (
            E[
                i, np.rint(2 * (u[:, None, :] + coarse[kk])).astype(int).clip(0, 131)
            ].mean(2)
            - 0.009 * prior[ids, None]
        )
        j, k = np.unravel_index(a.argmax(), a.shape)
        scores.append((a[j, k], f, d[k], ids[j]))
    if max(z for z, *_ in scores) < 0.21:
        return []
    out = []
    for score, f, d, j in scores:
        if score < 0.18:
            continue
        r, h, prior = bank(f, False)
        n = unit(
            dirs
            - np.repeat(np.asarray(rays) / np.asarray(dist)[:, None], 20, axis=0)
            * RAD[f]
        ).astype("f")
        u = (
            support(f, n @ r.astype("f"))
            + (h[:, None] - ctr[2]).astype("f") * n[:, 2]
            - 0.30 / s
        )
        yy, xx = np.mgrid[-4:5:2, -4:5:2]
        cand = d + np.c_[xx.ravel(), yy.ravel()].astype("f")
        delta = cand @ dirs[:, :2].T

        # A tilted surface has a smaller radial silhouette than its support.
        def radii(u):
            v = u.reshape(len(u), -1, 20)
            return np.minimum(
                v, np.minimum(np.roll(v, 1, 2), np.roll(v, -1, 2)) / 0.95106
            ).reshape(u.shape)

        idx = np.argsort(
            E[i, np.rint(2 * (u + d @ dirs[:, :2].T)).astype(int).clip(0, 131)].mean(1)
            - 0.008 * prior
        )[-64:]
        pred = radii((u[idx, None, :] + delta).reshape(-1, len(i)))
        v = E[i, np.rint(2 * pred).astype(int).clip(0, 131)].mean(
            1
        ) - 0.008 * np.repeat(prior[idx], len(cand))
        top = v.argsort()[-8:]
        ids = idx[top // len(cand)]
        orig = cand[top % len(cand)]
        yy, xx = np.mgrid[-1.5:1.6:0.5, -1.5:1.6:0.5]
        fine = (orig[:, None, :] + np.c_[xx.ravel(), yy.ravel()].astype("f")).reshape(
            -1, 2
        )
        ids = np.repeat(ids, xx.size)
        q = radii(u[ids] + fine @ dirs[:, :2].T)
        e = (
            E[i, np.rint(2 * q).astype(int).clip(0, 131)]
            .reshape(len(q), -1, 20)
            .mean(2)
        )
        val = e.mean(1) - 0.007 * prior[ids]
        a = val.argmax()
        k = ids[a]
        out.append(
            (
                float(val[a]),
                f,
                fine[a],
                k,
                e[a].round(2),
                np.r_[ctr[:2] + fine[a], h[k]],
                r[k],
            )
        )
    return sorted(out, reverse=True)


def recover(cams, c):
    out = arcs(cams, c)
    if not out:
        return
    z, f, _, _, e, ctr, r = out[0]
    margin = z - out[1][0] if len(out) > 1 else z
    if (
        z < 0.315
        or sum(e > 0.29) < 3
        or (
            margin < 0.025
            and len(out) > 1
            and not (f in KEYS[2:] and out[1][1] in KEYS[2:])
        )
    ):
        return
    p = Part(f, ctr, r, 1.42, margin, int(sum(e > 0.29)))
    p.arc = c.copy()
    return p
