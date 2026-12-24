"""The team HTTP path reads immutable images only. No driver calls or disk I/O."""
import logging
import secrets
import time

from .state import VIEWS


def pictures(key, row):
    import cv2
    import numpy as np

    def png(image):
        ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise ValueError("PNG encoding failed")
        return data.tobytes()

    def preview(image):
        if image.shape[1] > 800:
            image = cv2.resize(image, (800, round(800 * image.shape[0] / image.shape[1])))
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 83])
        if not ok:
            raise ValueError("JPEG encoding failed")
        return data.tobytes()

    # Input is already upright and aligned. Both PNGs come from the same exposure.
    bgr = np.ascontiguousarray(row["rgb"][:, :, ::-1])
    images = {"rgb": png(bgr), "preview": preview(bgr)}
    if key != "shoulder_up":
        depth = row.get("depth")
        if depth is None or depth.shape != bgr.shape[:2]:
            raise ValueError("Missing aligned depth")
        valid = np.isfinite(depth) & (depth > 0) & (depth <= 65.535)
        mm = np.zeros(depth.shape, np.uint16)
        mm[valid] = np.maximum(1, np.rint(depth[valid] * 1000)).astype(np.uint16)
        images["depth"] = png(mm)
        # Fixed range for comparison across cameras. Invalid pixels stay black.
        scale = np.clip(255 - mm.astype(np.float32) * (255 / 2500), 0, 255)
        colors = cv2.applyColorMap(scale.astype(np.uint8), cv2.COLORMAP_TURBO)
        colors[mm == 0] = 0
        images["colors"] = preview(colors)
    return images


class Pictures:
    def __init__(self):
        self.cache = {}
        self.last = {}

    def publish(self, key, row):
        if key not in VIEWS or self.last.get(key) == row["seq"]:
            return
        images = pictures(key, row)
        slot = (secrets.token_urlsafe(12), images)
        # Replace a tuple atomically. Keep two earlier pairs for downloads.
        self.cache[key] = (slot, *self.cache.get(key, ())[:2])
        self.last[key] = row["seq"]

    def links(self):
        return {key: slots[0][0] for key in VIEWS if (slots := self.cache.get(key))}

    def read(self, key, kind, slot=None):
        for token, images in self.cache.get(key, ()):
            if slot is None or slot == token:
                return images.get(kind)
        return None

    def run(self, src):
        while not src.stopped:
            try:
                for key, row in src.latest().items():
                    if src.stopped:
                        return
                    if key in VIEWS:
                        try:
                            self.publish(key, row)
                        except Exception:
                            logging.exception("Skipped team picture %s", key)
            except Exception:
                logging.exception("Team preview unavailable")
            time.sleep(4)
