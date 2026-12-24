"""Only geometry and reproducibility constrain the initial scene."""
from sorbonne_control.tasks import make
from sorbonne_control.layout import INV, FLOOR
from sorbonne_control.winter_layout import support_points, OTHER_DESIGNS, TIES_MM
from sorbonne.winter import (PIVOT, CAP, DIAMETERS, boughs, BOUGH_HALF_WIDTH,
                             HANGER_HALF_HEIGHT, HANGER_RADIUS)
import numpy as np, json
from itertools import combinations

trees = []
yaws, occupied = set(), set()
counts, diam, stars, styles, flips = set(), set(), set(), set(), set()
for seed in range(1000):
    for mode in ("ornaments", "snowmen"):
        w = make(mode, seed)
        s = w.props()
        if seed < 15:
            assert s == make(mode, seed).props()
        if mode == "snowmen":
            assert len(s) == 3 * len(w.names)
            for obj in s:
                assert not obj["winter"]["colored"]
                t = INV @ obj["pose"]
                heights = np.einsum("ij,j->i", support_points(obj["form"]), t[2,:3])
                assert np.isclose(heights.min()+t[2,3], .0001)
                flips.add((obj["form"], t[2,2] > 0))
        else:
            n = len(w.names) - 1
            assert s[1]["form"] == "leader" and s[-1]["name"] == "star"
            assert all(x["form"] != "tray" for x in s)
            stars.add(tuple(np.array(s[-1]["pose"])[:2,3]))
            sock = np.array(s[0]["winter"]["sockets"])
            pose = np.asarray(s[0]["pose"])
            axis = (INV @ pose)[:2, 0]
            yaws.add(int(np.floor(np.arctan2(axis[1], axis[0]) * 4 / np.pi)))
            ids = s[0]["winter"]["branch_ids"]
            assert len(set(ids)) == len(ids) == len(sock)
            occupied.update(ids)
            tips = np.asarray(list(boughs(s[0])))[ids, 1]
            pivots = sock + [0, 0, PIVOT]
            assert np.linalg.norm(pivots - tips, axis=1).max() < .011
            tied = [np.asarray(h["pose"])[:3, 3] for h in s if h["form"] == "hanger"]
            assert np.allclose(pivots @ pose[:3, :3].T + pose[:3, 3],
                               np.asarray(tied) + [0, 0, PIVOT], atol=1e-10, rtol=0)
            # Test every possible mounting site, including those without a
            # cup in this episode. Tightest clearance from each branch wire.
            centres = np.asarray(s[0]["winter"]["hanger_centres"])
            wires = np.asarray(list(boughs(s[0])))
            delta = centres[:, None, :] - wires[:, 0]
            rays = wires[:, 1] - wires[:, 0]
            u = np.clip((delta*rays).sum(2) / (rays*rays).sum(1), 0, 1)
            gap = np.linalg.norm(delta - u[:,:,None]*rays, axis=2)
            bound = np.hypot(HANGER_RADIUS, HANGER_HALF_HEIGHT) + BOUGH_HALF_WIDTH*np.sqrt(2.)
            assert gap.min() >= bound - 1e-12
            counts.add((n, len(sock) - n))
            assert min(np.linalg.norm(a-b) for a,b in combinations(sock,2)) >= max(DIAMETERS)/1000
            balls = s[2:2+n]
            tree = (INV @ s[0]["pose"])[:2,3]
            assert abs(tree[0]) <= .20
            trees.append(tree)
            assert np.array_equal(s[0]["pose"], s[1]["pose"])
            # Loose items stay outside the measured rigid crown radius.
            for obj in [*balls, s[-1]]:
                xy = (INV @ obj["pose"])[:2,3]
                radius = obj["size"][0]/2
                assert np.all(xy-radius >= FLOOR[:2]) and np.all(xy+radius <= FLOOR[2:])
                assert np.linalg.norm(tree-xy) >= radius+s[0]["size"][0]/2
            for b in balls:
                diam.add(round(b["size"][0]*1000))
                assert (INV @ b["pose"])[2,2] < 0 and b["winter"]["offset"] > 0
                styles.add((b["winter"]["design"], b["winter"]["patterned"]))
            for a,b in combinations(balls,2):
                assert np.linalg.norm(np.array(a["pose"])[:3,3]-np.array(b["pose"])[:3,3]) > (
                    (a["size"][0]+b["size"][0])/2 + 2*CAP)
assert len(yaws) == 8 and occupied == set(TIES_MM)
trees = np.asarray(trees)
assert np.all(trees.min(0) < 0) and np.all(trees.max(0) > 0)
assert len(np.unique(trees[:,0])) == len(np.unique(trees[:,1])) == len(trees)
print("tree XY mm", np.round([trees.min(0)*1000,trees.max(0)*1000],1),
      "nearest centre mm",round(np.linalg.norm(trees,axis=1).min()*1000,2))
assert len(counts)==32 and tuple(sorted(diam))==DIAMETERS
from sorbonne.noel import THREAD_COLORS
expected = {(i, state) for i in OTHER_DESIGNS for state in (False, True)}
assert len(stars)==1000 and styles == expected | {(0, False)} | {(i, True) for i in THREAD_COLORS} and len(flips)==10
print(json.dumps(dict(per_task=1000,counts=len(counts),diameters=sorted(diam),
                      star_positions=len(stars),finishes=len(styles),snow_orientations=len(flips))))
