"""Check the real-ornament subset without relying on fixed ball indices."""
from collections import Counter

import numpy as np
from sorbonne.winter import DIAMETERS
from sorbonne.noel import THREAD_COLORS, PLASTIC, linear
from sorbonne.winter_visual import batches, WHITE
from sorbonne_control.winter_layout import ball_set, generate, OTHER_DESIGNS


def test():
    assert DIAMETERS == (50, 55, 60, 65, 70, 75, 80)
    for d in (45, 49, 51, 79, 81, 85, 90, 95):
        try:
            generate("ornaments", 23, diameter=d)
        except ValueError as exc:
            assert "diameter" in str(exc)
        else:
            raise AssertionError(d)
    groups = Counter()
    for seed in range(1000):
        for count in range(3, 11):
            a, refs = ball_set(seed, count, None, np.random.default_rng(seed))
            assert 1 <= (a == 80).sum() <= 2 and 1 <= (a == 50).sum() <= 2
            assert set(a) <= set(DIAMETERS)
            assert set(refs) == set(np.flatnonzero((a == 80) | (a == 50)))
            assert all(refs[i] == (0, True) for i in np.flatnonzero(a == 80))
            small = [refs[i] for i in np.flatnonzero(a == 50)]
            assert len(small) == len(set(small))
            assert all(d in THREAD_COLORS and not white for d, white in small)
            groups.update([((a == 80).sum(), (a == 50).sum())])
    colors = set()
    assert set(THREAD_COLORS.values()) == {
        (20, 122, 57), (24, 58, 158), (241, 238, 222), (249, 168, 22), (239, 126, 185)
    }
    for seed in range(40):
        specs = generate("ornaments", seed)
        balls = [s for s in specs if s["form"] == "ornament"]
        sizes = [round(s["size"][0] * 1000) for s in balls]
        assert 1 <= sizes.count(80) <= 2 and 1 <= sizes.count(50) <= 2
        for b, size in zip(balls, sizes):
            w = b["winter"]
            if size == 80:
                assert b["color"] == list(linear((232, 15, 44))) and not w["patterned"]
                assert w["white_mount"] and list(batches(b))[1][0] == WHITE
            if size == 50:
                assert w["patterned"] and w["design"] in THREAD_COLORS
                assert b["color"] == list(linear(THREAD_COLORS[w["design"]]))
                assert list(batches(b))[1][0] == PLASTIC
                colors.add(w["design"])
            else:
                assert w["design"] not in THREAD_COLORS
            if size != 80:
                assert not w.get("white_mount") and list(batches(b))[1][0] == PLASTIC
                assert b["color"] != list(linear((232, 15, 44)))
                if size != 50:
                    assert w["design"] in OTHER_DESIGNS
                    assert w["design"] not in (0, 4, 7, 9, 13)
        assert not any(s["winter"].get("white_mount") for s in specs if s["form"] == "hanger")
    assert colors == set(THREAD_COLORS)
    print("PASS 8000 combinations, 40 scenes, white iff Ø80, all other mounts red", dict(groups))


if __name__ == "__main__":
    test()
