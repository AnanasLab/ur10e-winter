"""Exercise the actual packaged assets and the smooth and patterned finishes."""
from PIL import Image
import numpy as np
from sorbonne.winter_visual import NOEL, batches, noel, bauble_uv
from sorbonne.noel import DESIGNS, PLASTIC, RED, THREAD_COLORS
from sorbonne.winter_visual import WHITE
from sorbonne.winter import DIAMETERS, CAP, PIVOT, Field
from sorbonne_control.tasks import make
from probe import assembled


def test():
    for design, colors in enumerate(DESIGNS):
        with Image.open(NOEL / f'{design:02d}.png') as img:
            assert img.size == (1024,512)
        assert tuple(bytes.fromhex(colors[0])) != RED
    for design, rgb in THREAD_COLORS.items():
        with Image.open(NOEL / f'{design:02d}.png') as img:
            assert img.size == (1024, 512)
            mean = np.median(np.asarray(img)[240:272], axis=(0, 1))
            assert np.max(abs(mean - rgb)) < 6
        assert rgb != RED
    for d in DIAMETERS:
        spec = make("ornaments", 8, count=10, extra=3, diameter=d).props()
        expected = {50: {True}, 80: {False}}.get(d, {False, True})
        assert {s["winter"]["patterned"] for s in spec[2:12]} == expected
        if d == 50:
            assert {s["winter"]["design"] for s in spec[2:12]} == set(THREAD_COLORS)
            for s in spec[2:12]:
                assert list(batches(s))[1][0] == PLASTIC
        shell, cap = list(batches(spec[2]))
        (top,) = list(batches(spec[12]))
        assert top[0] == PLASTIC
        assert cap[0] == (WHITE if d == 80 else PLASTIC)
        for c,v,f in (shell, cap, top):
            assert np.isfinite(v).all() and f.min() >= 0 and f.max() < len(v)
        uv = bauble_uv(shell[2])
        assert uv.min() >= 0 and uv.max() <= 1 and np.ptp(uv[:,:,0],axis=1).max() < .02
        r = d/2000
        assert abs(cap[1][:,2].max() - (r+CAP)) < 1e-6
        assert abs(top[1][:,2].min()) < 1e-6 and np.min(np.abs(top[1][:,2]-PIVOT)) < 1e-6
        v,_ = noel("B2-Seat",r)
        distances = np.linalg.norm(v+[0,0,r+CAP],axis=1)-r
        assert -5e-5 < distances.min() < 5e-5
        scene = {s['name']: s for s in assembled(spec)}
        state = {k: dict(pose=np.asarray(s['pose']), velocity=np.zeros(6)) for k,s in scene.items()}
        pairs = list(Field(scene).forces(state))
        assert len(pairs)==20
        for a,b in zip(pairs[::2], pairs[1::2]):
            assert np.allclose(a[1],b[1]) and a[2][2] > 9.81*scene[a[0]]['mass']
            assert np.allclose(a[2],-b[2]) and np.allclose(a[3],-b[3])
    print("Noël seats, red meshes, seam, forces OK", DIAMETERS)


if __name__ == "__main__":
    test()
