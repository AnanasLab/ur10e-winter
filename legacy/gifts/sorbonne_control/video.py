"""Debug recording only. The policy receives unlabelled, full-resolution RGB."""

import subprocess
from pathlib import Path
import cv2 as cv
import numpy as np


class Video:
    def __init__(self, path):
        self.path = Path(path)
        self.pipe = None
        cv.setNumThreads(2)

    def __call__(self, tick, q, rgb):
        if tick < 0:
            return
        if self.pipe is None:
            self.pipe = subprocess.Popen(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-n",
                    "-f",
                    "rawvideo",
                    "-s",
                    "1920x1200",
                    "-pix_fmt",
                    "rgb24",
                    "-r",
                    "15",
                    "-i",
                    "-",
                    "-vf",
                    "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                    "-colorspace",
                    "bt709",
                    "-color_primaries",
                    "bt709",
                    "-color_trc",
                    "bt709",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-threads",
                    "4",
                    "-crf",
                    "16",
                    "-movflags",
                    "+faststart",
                    str(self.path / "transfer.mp4"),
                ],
                stdin=subprocess.PIPE,
            )
        canvas = np.full((1200, 1920, 3), (12, 23, 34), np.uint8)
        for i, (name, label) in enumerate(
            [
                ("wrist", "01   Wrist   /   D405"),
                ("shoulder_down", "02   Shoulder   /   D415"),
                ("left", "03   Left   /   D455"),
                ("right", "04   Right   /   D455"),
            ]
        ):
            x = 960 * (i % 2)
            y = 600 * (i // 2)
            pic = rgb[name]
            h, w = pic.shape[:2]
            width = min(952, round(536 * w / h))
            height = round(width * h / w)
            left = x + (960 - width) // 2
            canvas[y + 58 : y + 58 + height, left : left + width] = cv.resize(
                pic, (width, height), interpolation=cv.INTER_AREA
            )
            cv.putText(
                canvas,
                label,
                (x + 30, y + 39),
                cv.FONT_HERSHEY_DUPLEX,
                0.8,
                (234, 242, 245),
                1,
                cv.LINE_AA,
            )
            cv.putText(
                canvas,
                f"{tick * 0.008:.3f} s",
                (x + 780, y + 39),
                cv.FONT_HERSHEY_DUPLEX,
                0.73,
                (95, 204, 182),
                1,
                cv.LINE_AA,
            )
        self.pipe.stdin.write(canvas)
        if tick in (0, 325, 400, 425, 450, 525, 550):
            cv.imwrite(
                str(self.path / f"views-{tick}.jpg"),
                canvas[:, :, ::-1],
                [cv.IMWRITE_JPEG_QUALITY, 94],
            )

    def close(self):
        if self.pipe:
            self.pipe.stdin.close()
            if self.pipe.wait():
                raise RuntimeError("ffmpeg failed")
