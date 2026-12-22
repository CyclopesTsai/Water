"""Sky radiance seen by the water. Reads build/sky/refl.npy written by sky.py (x = F tan(az) in [-260, 260] vh,
rows = elevation 0..60 deg); without it a crude analytic sky is used so the builder still runs."""
import math
from pathlib import Path
import numpy as np
from scene import *

_REFL = Path(__file__).resolve().parent.parent / 'build' / 'sky' / 'refl.npy'
_refl = None
USE_BAKED = True


def analytic(az, el):
    el = np.clip(el, 0, None)
    zen = np.array([.10, .24, .62])
    hor = np.array([.62, .72, .84]) * 1.25
    t = 1 - np.exp(-el / math.radians(13))
    sky = hor + (zen - hor) * t[..., None]
    cosg = np.cos(el) * math.cos(SUN_EL) * np.cos(az - SUN_AZ) + np.sin(el) * math.sin(SUN_EL)
    g = np.arccos(np.clip(cosg, -1, 1))
    sunc = np.array([1.0, .86, .62])
    glow = 2.2 * np.exp(-g / math.radians(5)) + .9 * np.exp(-g / math.radians(16)) + .25 * np.exp(-g / math.radians(45))
    return sky + sunc * glow[..., None]


def sky(az, el):
    """linear RGB radiance toward azimuth az, elevation el (radians, arrays of equal shape)."""
    global _refl
    if USE_BAKED and _REFL.exists():
        if _refl is None:
            _refl = np.load(_REFL).astype(np.float32)
        h, w, _ = _refl.shape
        from scipy.ndimage import map_coordinates
        x = (F * np.tan(np.clip(az, -1.2, 1.2)) + 260) / 520 * w - .5
        y = np.clip(el, 0, None) * F * 4 - .5            # rows are linear in elevation: e = y / F rad, 4 px per vh
        return np.stack([map_coordinates(_refl[..., c], [y, x], order=1, mode='nearest') for c in range(3)], -1) 
    return analytic(az, el)
