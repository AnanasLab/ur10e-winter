"""Offline: read camera calibration independently of the target labels."""

import numpy as np
import cv2 as cv


def calibrated(meta):
    from geometry import Project, rig

    if "cameras" not in meta:
        return rig(meta["q"])
    out = {}
    for name, sensor in meta["cameras"].items():
        camera = Project.__new__(Project)
        camera.name = name
        camera.K = np.array(sensor["K"], float)
        camera.wh = np.array(sensor["wh"])
        camera.D = np.array(sensor.get("D", np.zeros(5)), float)
        camera.P = np.array(sensor["P"], float)
        camera.C = np.linalg.inv(camera.P)
        camera.r = cv.Rodrigues(camera.P[:3, :3])[0]
        camera.t = camera.P[:3, 3].copy()
        out[name] = camera
    return out
