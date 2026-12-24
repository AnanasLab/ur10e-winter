"""Check that the depth-only acrylic pass is equivalent with and without lighting effects."""
from unittest.mock import patch
import numpy as np
from sorbonne.native import Native, mj
import sdk


def test(task, seed, quality):
    capture = Native.capture
    original = mj.mjr_render
    flags = mj.mjtRndFlag
    checked = set()

    def compare(device, links, cameras, objects):
        rgb, depth, timing = capture(device, links, cameras, objects)
        if checked:
            return rgb, depth, timing
        extra = 0

        def reference(view, scene, context):
            nonlocal extra
            if scene.flags[flags.mjRND_CULL_FACE]:
                return original(view, scene, context)
            extra += 1
            assert not scene.flags[flags.mjRND_SHADOW]
            assert not scene.flags[flags.mjRND_REFLECTION]
            before = scene.flags.copy()
            try:
                scene.flags[flags.mjRND_SHADOW] = quality != "mj-low"
                scene.flags[flags.mjRND_REFLECTION] = True
                return original(view, scene, context)
            finally:
                scene.flags[:] = before

        initial = device.scn.flags.copy()
        with patch.object(mj, "mjr_render", reference):
            ref1, z1, _ = capture(device, links, cameras, objects)
            ref2, z2, _ = capture(device, links, cameras, objects)
        np.testing.assert_array_equal(initial, device.scn.flags)
        after, z3, _ = capture(device, links, cameras, objects)
        assert extra == 8 and len(rgb) == len(depth) == 4
        # Repeated rasterization can change the last bit of an 8-bit channel,
        # even with the same flags. Keep the depth comparison bit-for-bit.
        for k in rgb:
            for other in (z1, z2, z3):
                np.testing.assert_array_equal(depth[k], other[k])
            for other in (ref1, ref2, after):
                np.testing.assert_allclose(rgb[k], other[k], rtol=0, atol=1)
            checked.add(k)

        def differences(a, b):
            return sum(np.count_nonzero(a[k] != b[k]) for k in a)

        print(task, quality, "RGB changes (reference repeat, fast repeat, cross)",
              differences(ref1, ref2), differences(rgb, after), differences(rgb, ref1),
              "of", sum(a.size for a in rgb.values()), flush=True)
        return rgb, depth, timing

    with patch.object(Native, "capture", compare), sdk.make(
        task, engine="mujoco", quality=quality, limit=10
    ) as env:
        obs, _ = env.reset(seed=seed)
        assert checked == set(obs["images"]) == set(obs["depth"])
        env.step({"finish": True})
    print("Depth identical, RGB within one level", task, seed, quality, sorted(checked), flush=True)


if __name__ == "__main__":
    for q in ("mj", "mj-low"):
        for t, seed in (("ornaments", 23), ("tree", 7), ("snowmen", 0)):
            test(t, seed, q)
