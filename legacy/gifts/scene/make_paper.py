"""Generate the texture library once. Only the PNGs are used during RTX capture."""

from PIL import Image, ImageDraw
from pathlib import Path
import math, random

P = Path(__file__).parent / "paper"
P.mkdir(exist_ok=True)
rng = random.Random(3125)


def star(d, x, y, n, r, color, inner=0.45):
    d.polygon(
        [
            (
                x + math.sin(i * math.pi / n) * r * (1 if i % 2 == 0 else inner),
                y - math.cos(i * math.pi / n) * r * (1 if i % 2 == 0 else inner),
            )
            for i in range(n * 2)
        ],
        color,
    )


for i, bg in enumerate(
    [
        "#bc182b",
        "#134a68",
        "#0a704d",
        "#f3b235",
        "#34429b",
        "#d84972",
        "#f7e1b9",
        "#66aeb5",
    ]
):
    im = Image.new("RGB", (512, 512), bg)
    d = ImageDraw.Draw(im)
    ink = "#9b2130" if i in (3, 6) else "#ffedcb"
    if i in (3, 5):
        for k in range(0, 512, 64):
            for a, w in [(0, 12), (15, 3)]:
                d.line((0, k + a, 512, k + a), ink, w)
                d.line((k + a, 0, k + a, 512), ink, w)
    else:
        for n in range(7):
            for j in range(7):
                x = 85 * j + 42 * (n % 2)
                y = n * 85
                if i in (2, 6):
                    for k in range(3):
                        b = y + k * 12
                        d.polygon(
                            [
                                (x, b - 26),
                                (x + 13 + k * 4, b - 2),
                                (x - 13 - k * 4, b - 2),
                            ],
                            ink,
                        )
                    d.line((x, y, x, y + 30), ink, 5)
                elif i in (0, 7):
                    for a in range(6):
                        c = math.cos(a * math.pi / 3)
                        s = math.sin(a * math.pi / 3)
                        d.line((x, y, x + 27 * c, y + 27 * s), ink, 4)
                        for k in [-8, 8]:
                            d.line(
                                (
                                    x + 14 * c,
                                    y + 14 * s,
                                    x + 22 * c + k * s,
                                    y + 22 * s - k * c,
                                ),
                                ink,
                                3,
                            )
                else:
                    star(d, x, y, 5, 25, ink)
                d.ellipse((x + 33, y + 29, x + 42, y + 38), fill=ink)
    # The plain and banded variants have identical ink and paper seams.
    bands = ["#ffcb55", "#e12631", "#fff3cd", "#167253", "#86daf2"]
    for j, band in [*enumerate(bands), ("plain", None)]:
        out = im.copy()
        d = ImageDraw.Draw(out)
        for k in () if band is None else (0, 1):
            for w, color in [(60, "#813b26"), (55, band), (46, "#fff0bd"), (40, band)]:
                d.line((256, 0, 256, 512) if k else (0, 256, 512, 256), color, w)
        d.line([(0, 486), (512, 485)], "#7c5a46", 2)
        d.line([(10, 0), (12, 512)], "#ffe8b2", 2)
        out.save(P / f"{i}-{j}.png")
im = Image.new("RGB", (2048, 1024), "#064a30")
d = ImageDraw.Draw(im)
for k in range(22000):
    x = rng.randrange(2048)
    y = rng.randrange(1024)
    d.line(
        (x, y, x + rng.randrange(-24, 25), y + rng.randrange(12, 46)),
        rng.choice(["#005038", "#0a633e", "#034127", "#12865b", "#003a27"]),
        rng.randrange(2, 7),
    )
for h in range(100, 1010, 195):
    d.line(
        [(i, h + 27 * math.sin(i * math.pi / 128)) for i in range(2048)], "#f3b635", 7
    )
for i in range(360):
    star(
        d, rng.randrange(2048), rng.randrange(1024), 4, rng.randrange(4, 14), "#ffe29a"
    )
im.save(P / "pine.png")
