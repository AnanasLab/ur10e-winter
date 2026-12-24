"""MuJoCo must see both sides of each tree's flat needle strips."""
import numpy as np

from sorbonne import winter_fir, winter_visual
from sorbonne.native import vertex_data
from sorbonne.winter import solids, FIR_OFFSET, leader_root
from sorbonne_control.winter_layout import generate


def check(records, palette):
    seen = set()
    for rec in records:
        original = rec["data"]
        before = original.copy()
        faces = vertex_data(rec).reshape(-1, 3, 8)
        np.testing.assert_array_equal(original, before)
        n = len(original) // 3
        if rec["diffuse"] not in palette:
            assert len(faces) == n
            continue
        seen.add(rec["diffuse"])
        assert len(faces) == 2 * n
        front, back = faces[:n], faces[n:, [0, 2, 1]]
        np.testing.assert_array_equal(front[:, :, :3], back[:, :, :3])
        np.testing.assert_array_equal(front[:, :, 3:6], -back[:, :, 3:6])
        np.testing.assert_array_equal(front[:, :, 6:], back[:, :, 6:])
    assert seen == set(palette)


if __name__ == "__main__":
    fir, leader, ball = generate("ornaments", 23)[:3]
    # Same planter, trunk, 29 wires and all needle triangles, translated
    # from the Gifts COM to the planter frame under the leader.
    actual = list(winter_visual.batches(fir))
    for i, (color, v, faces) in enumerate(winter_fir.batches()):
        c, vertices, triangles = actual[i]
        assert c == color
        np.testing.assert_array_equal(vertices, (v + FIR_OFFSET + [0, 0, winter_fir.COM]).astype("f"))
        np.testing.assert_array_equal(triangles, faces)
    fixed = list(solids(fir))
    shared = list(winter_fir.solids())
    shift = FIR_OFFSET + [0, 0, winter_fir.COM]
    np.testing.assert_allclose(fixed[0]["vertices"], np.array(shared[0]["vertices"]) + shift)
    for i in range(2, len(shared)):
        np.testing.assert_allclose(fixed[i]["p"], shared[i]["p"] + shift)
        np.testing.assert_array_equal(fixed[i]["q"], shared[i]["q"])
        np.testing.assert_array_equal(fixed[i]["size"], shared[i]["size"])
    assert len(shared) == 31 and leader_root(leader) == .455
    print("Gifts geometry matches", sum(len(f) for c, v, f in winter_fir.batches()), "triangles")
    check(winter_visual.raster_records(fir), winter_visual.PINE)
    check(winter_fir.raster_records({"name": "tree"}), winter_fir.PINE)
    for obj in (leader, ball):
        for rec in winter_visual.raster_records(obj):
            assert len(vertex_data(rec)) == len(rec["data"])
    print("Both fir canopies have matching back faces, other geometry unchanged")
