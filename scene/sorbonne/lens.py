"""Sensor pixels map to a slightly larger, centred pinhole product."""
from functools import lru_cache
import cv2 as cv
import numpy as np
from .model import RIG


@lru_cache(maxsize=None)
def pinhole(name):
    """Return internal intrinsics and the unclipped sensor-to-pinhole map.

    Pixel pitch is unchanged. Symmetric padding shifts the principal point
    and the image centre together, including on off-axis cameras.
    """
    rig=RIG[name]
    w,h=rig['size']
    if not any(rig['D']):
        return rig,None
    K=np.array(rig['K'],dtype=float)
    grid=np.indices((h,w),np.float32)[::-1].transpose(1,2,0).copy()
    xy=cv.undistortPoints(grid.reshape(-1,1,2), K, np.asarray(rig['D']), P=K).reshape(h,w,2)
    if not np.isfinite(xy).all():raise ValueError('Non-finite rays: '+name)
    bounds=xy.reshape(-1,2)
    pad=np.maximum(0,np.maximum(-bounds.min(0),bounds.max(0)-[w-1,h-1]))
    # RTX-speed showed a 3-column seam plus the bilinear footprint at the
    # source boundary. Four and eight spare pixels give the same edge
    # contrast on the wrist at the previous HOME. Keep the smaller halo.
    pad=np.ceil(pad).astype(int)+4
    K[:2,2]+=pad
    xy+=pad.astype('f')
    xy.flags.writeable=False
    return dict(rig,size=([w,h]+2*pad).tolist(),K=K.tolist()),xy
