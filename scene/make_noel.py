"""Bake the five supplied Noël STL parts and the seamless bauble maps. Offline only."""
from pathlib import Path
import sys
from hashlib import sha256
import numpy as np
from PIL import Image, ImageDraw
from sorbonne.noel import DESIGNS, THREAD_COLORS

OUT = Path(__file__).resolve().parent / "winter" / "noel"


def parts(folder):
    for part, shift, flip in [('A1-Tree',0,False), ('A2-Eye',2.56,False),
                              ('Ring',1.64,False), ('B1-Ball',0,True), ('B2-Seat',2.56,True)]:
        # Binary STL, cluster submillimetre thread detail for the camera mesh.
        path = folder / (part + '.stl')
        points = np.fromfile(path, dtype=[('normal','3f'),('v','9f'),('attr','u2')],
                             offset=84)['v'].reshape(-1,3).astype(float)
        _, ids = np.unique(np.round(points/.24).astype('i'), axis=0, return_inverse=True)
        ids = ids.reshape(-1)
        v = np.column_stack([np.bincount(ids, x) / np.bincount(ids) for x in points.T])
        f = ids.reshape(-1,3)
        f = f[(np.diff(np.sort(f),axis=1)>0).all(1)]
        v[:,2] += shift
        if flip:
            v[:,1:] *= -1
        print(part,len(f),v.min(0),v.max(0))
        np.savez_compressed(OUT / part, v=v.astype('f'), f=f.astype('i'))


def texture(index, colors):
    bg, snow, gold, dark = ['#'+c for c in colors]
    img = Image.new('RGB',(2048,1024),bg)
    pen = ImageDraw.Draw(img)

    def line(x, y, angle, length, color, width):
        a, b = x + length*np.cos(angle), y + length*np.sin(angle)
        pen.line((x,y,a,b),color,width)
        return a,b

    def dot(x,y,r,c):
        pen.ellipse((x-r,y-r,x+r,y+r),c)

    def star(x,y,r,n,c):
        angles = np.arange(2*n)*np.pi/n - np.pi/2
        pen.polygon([(x+r*m*np.cos(a),y+r*m*np.sin(a))
                     for a,m in zip(angles,[1,.4]*n)], c)

    def flake(x,y,r,c):
        for a in np.arange(6)*np.pi/3 + np.pi/2:
            u,v = line(x,y,a,r,c,15)
            dot(u,v,10,c)
            for j in (-1,1):
                line(.46*x+.54*u,.46*y+.54*v,a+j*.85,.33*r,c,12)
        dot(x,y,r*.19,gold)

    def band(y,h,c):
        pen.rectangle((0,y-h,2048,y+h),c)

    style = index%8
    if style in (0,1,2,3):
        for s in [-1,1]:
            band(512+s*217,32,dark)
            band(512+s*217,13,gold)
            band(512+s*171,4,snow)
            for x in range(0,2100,128):
                star(x,512+s*306,40,4,snow)
                dot(x+64,512+s*306,10,gold)
        for x in range(0,2304,512):
            if style==0:
                flake(x,512,130,snow)
                star(x+256,512,65,4,gold)
            elif style==1:
                for h,w in ((-30,115),(-87,85),(-136,55)):
                    pen.polygon([(x,512+h),(x-w,615+h),(x+w,615+h)],snow)
                pen.rectangle((x-16,580,x+16,635),gold)
                star(x,385,31,5,gold)
                flake(x+256,512,76,gold)
            elif style==2:
                for w,c in ((149,snow),(124,dark),(101,gold),(67,bg)):
                    pen.polygon([(x-w,512),(x,512-w),(x+w,512),(x,512+w)],c)
                star(x,512,56,8,snow)
                star(x+256,512,91,4,snow)
            else:
                for a in np.arange(8)*np.pi/4:
                    u,v=line(x,512,a,107,snow,21)
                    dot(u,v,21,gold)
                star(x,512,88,8,gold)
                star(x+256,512,86,5,snow)
    elif style==4:
        for x in range(-1024,2304,256):
            for dx,w,c in ((0,87,snow),(80,23,gold),(127,30,dark)):
                pen.line((x+dx,0,x+dx+920,1024),c,w)
    elif style==5:
        for j in range(7):
            for x in range(-256,2305,256):
                u,v=x+128*(j%2),92+140*j
                dot(u,v,60,gold)
                dot(u,v,48,dark if j%2 else snow)
                star(u,v,40,4,snow if j%2 else bg)
    elif style==6:
        for j in range(6):
            for x in range(-256,2305,256):
                u,v=x+128*(j%2),98+166*j
                for r,c in ((144,gold),(125,bg),(92,snow),(83,dark)):
                    pen.pieslice((u-r,v-r,u+r,v+r),180,360,c)
                dot(u,v-43,16,gold)
    else:
        for j in range(5):
            for x in range(-256,2305,512):
                u,v=x+256*(j%2),104+204*j
                star(u,v,110,5,snow if j%2 else gold)
                star(u+254,v,58,4,gold if j%2 else snow)
                for dx in [-123,123]:
                    dot(u+dx,v-72,12,snow)
                    dot(u+dx,v+70,12,gold)
    img.resize((1024,512), Image.Resampling.LANCZOS).save(OUT / f'{index:02d}.png')


def thread_maps():
    """Bake a pair of opposed windings on a 50 mm sphere, in spherical UVs."""
    h, w = 512, 1024
    theta = (np.arange(h)[:, None] + .5) * np.pi / h
    phi = (np.arange(w)[None, :] + .5) * (2 * np.pi / w)
    radius = 25 * np.sin(theta)
    # Twenty brass-coloured strands in each direction. Measure width in mm
    # along each parallel, so the strands gather at the two poles.
    pitch = 2 * np.pi / 20
    turn = pitch * (.5 - theta / np.pi) * 2
    warp = .007 * np.sin(2 * phi + 3 * theta) + .004 * np.sin(7 * phi - 4 * theta)
    t = phi + warp
    f = (t + turn + pitch / 2) % pitch - pitch / 2
    g = (t - turn + pitch / 2) % pitch - pitch / 2
    distance = np.minimum(abs(f), abs(g)) * radius
    edge = np.maximum(.048, radius * np.pi / w)
    def coverage(width):
        return np.clip(.5 + (width - distance) / (2 * edge), 0., 1.)
    cord = coverage(.195)
    shadow = (coverage(.29) - cord) * .32
    # The light edge follows the spun thread. Keep the satin ground smooth.
    twist = np.cos(236 * theta + 20 * t + np.where(abs(f) < abs(g), f, g) * 295)
    gleam = np.exp(-((distance - .074) / .064)**2)
    gold = (.81 + .18 * gleam + .105 * twist + .08 * twist**4)[..., None] * [255, 195, 59]
    gold += (55 * gleam * np.maximum(twist, 0.)**2)[..., None] * [1., 1.15, 2.]
    satin = 1. + .017 * np.sin(361 * t + 2 * theta) + .012 * np.sin(239 * t - theta)
    for index, rgb in THREAD_COLORS.items():
        ground = ((1 - cord - shadow) * satin)[..., None] * rgb
        data = np.clip(np.rint(ground + cord[..., None] * gold), 0, 255).astype('uint8')
        Image.fromarray(data).save(OUT / f'{index:02d}.png')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    if len(sys.argv)>1:
        parts(Path(sys.argv[1]))
    for i,colors in enumerate(DESIGNS):
        texture(i,colors)
    thread_maps()
    files = sorted([*OUT.glob('*.png'), *OUT.glob('*.npz')])
    OUT.with_suffix(".sha256").write_text("".join(
        f"{sha256(p.read_bytes()).hexdigest()}  winter/noel/{p.name}\n" for p in files
    ))
