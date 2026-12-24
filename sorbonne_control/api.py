"""Stable student-facing control API primitives and validation."""
from __future__ import annotations
from typing import NamedTuple, Any
import numpy as np
from sorbonne.model import CAMERAS

API_VERSION = "winter-control-v1"
CAMERA_NAMES = tuple(CAMERAS)
OBSERVATION_FIELDS = (
    "image", "images", "depth", "camera_info", "q", "dq", "gripper_width",
    "q_image", "image_age", "time", "motion_blocked",
)


class Action(NamedTuple):
    """One absolute target submitted for the next policy interval."""
    q_target: np.ndarray | None
    gripper_width: float | None
    finish: bool = False


def _joint_target(value: Any) -> np.ndarray:
    q = np.asarray(value, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("q_target must be six finite joint angles")
    q = np.ascontiguousarray(q, dtype=float)
    q.flags.writeable = False
    return q


def _width(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("gripper_width must be a finite number")
    try:
        width = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("gripper_width must be a finite number") from exc
    if not np.isfinite(width) or not 0.0 <= width <= 0.14:
        raise ValueError("gripper_width must be between 0 and 0.14 metres")
    return width


def action(value: Any) -> Action:
    """Normalize the only accepted policy results into an immutable Action."""
    if isinstance(value, Action):
        if value.finish:
            return Action(None, None, True)
        return Action(_joint_target(value.q_target), _width(value.gripper_width), False)
    if type(value) is dict:
        if value == {"finish": True}:
            return Action(None, None, True)
        raise ValueError("Expected Action or {'finish': True}")
    if isinstance(value, tuple) and len(value) == 2:
        return Action(_joint_target(value[0]), _width(value[1]), False)
    raise ValueError("Expected Action(q_target, gripper_width) or finish=True")


def freeze_array(value, *, dtype=None):
    if value is None:
        return None
    a = np.asarray(value, dtype=dtype)
    a = np.ascontiguousarray(a)
    a.flags.writeable = False
    return a


def validate_observation(obs: dict, cameras=CAMERA_NAMES) -> dict:
    """Validate and freeze the flat observation kept for wire compatibility."""
    if type(obs) is not dict or set(obs) != set(OBSERVATION_FIELDS):
        raise ValueError("observation fields do not match winter-control-v1")
    images = obs["images"]
    depths = obs["depth"]
    empty_capture = not images and not depths and not obs["camera_info"]
    if not empty_capture and (set(images) != set(cameras) or set(depths) != set(cameras) or set(obs["camera_info"]) != set(cameras)):
        raise ValueError("observation camera set does not match the environment")
    for field in ("q", "dq"):
        value = np.asarray(obs[field], dtype=float)
        if value.shape != (6,) or not np.isfinite(value).all():
            raise ValueError(f"{field} must contain six finite values")
    if not np.isfinite(float(obs["gripper_width"])) or not 0.0 <= float(obs["gripper_width"]) <= 0.14:
        raise ValueError("gripper_width is outside the public range")
    for field in ("time", "image_age"):
        if obs[field] is not None and (not np.isfinite(float(obs[field])) or float(obs[field]) < 0.0):
            raise ValueError(f"{field} must be non-negative and finite")
    out = dict(obs)
    out["q"] = freeze_array(obs["q"], dtype=float)
    out["dq"] = freeze_array(obs["dq"], dtype=float)
    out["q_image"] = freeze_array(obs["q_image"], dtype=float)
    out["images"] = {k: freeze_array(v, dtype=np.uint8) for k, v in images.items()}
    out["depth"] = {k: freeze_array(v, dtype=np.float32) for k, v in depths.items()}
    out["camera_info"] = {k: dict(v) for k, v in obs["camera_info"].items()}
    if out["q"].shape != (6,) or out["dq"].shape != (6,):
        raise ValueError("q and dq must contain six joints")
    if out["q_image"] is not None and out["q_image"].shape != (6,):
        raise ValueError("q_image must contain six joints")
    if not empty_capture:
        for k in cameras:
            rgb, depth = out["images"][k], out["depth"][k]
            if rgb.ndim != 3 or rgb.shape[-1] != 3 or depth.ndim != 2 or depth.shape != rgb.shape[:2]:
                raise ValueError(f"invalid image/depth shape for {k}")
            info = out["camera_info"][k]
            if tuple(info.get("size", ())) != (rgb.shape[1], rgb.shape[0]):
                raise ValueError(f"camera_info size does not match image for {k}")
            if tuple(info.get("depth_size", ())) != (depth.shape[1], depth.shape[0]):
                raise ValueError(f"camera_info depth_size does not match depth for {k}")
            if info.get("depth_aligned_to_rgb") is not True:
                raise ValueError(f"depth must be aligned to RGB for {k}")
    return out
