"""Scene constants shared by the bakers and the page builder (lengths in vh unless noted)."""
import math

F = 160.0                 # focal length
HORIZON = 40.0            # horizon line, from the top of the viewport
OVER = 0.0                # overscan below the bottom edge
SEA = 100 - HORIZON + OVER
CAM_M = 8.0               # camera height in metres
M = 5.0                   # vh per metre in the CSS 3D world
H = CAM_M * M
SUN_AZ = math.radians(-11)
SUN_EL = math.radians(17)
G = 9.81

NX, NY = 512, 256         # wave texture size (texels are twice as long along the view axis)
STD = 0.26                # stored std of the slope vector of every wave texture, before soft clipping
SOFT = 0.49               # slopes are soft-clipped (tanh) to +-SOFT around mid-gray

# Wave trains. Each band (factor ~3.2 in wavelength) has one or two textures with slightly different
# headings so the pattern evolves instead of sliding. Lengths in metres, heading in degrees (0 = toward
# the camera, + = to the right), sigma = rms slope of one texture, chop = crest sharpening,
# fade = (start, end) distance over which the band is removed (None = kept to the horizon).
def _band(key, lmin, lmax, sigma, heads, spread, chop, fade, patch=0., draw=True, dens=1.):
    return [dict(name=f'{key}{i + 1}', band=key, tile=round(64 * lmin * (1 if i == 0 else .83), 2), lmin=lmin, lmax=lmax,
                 heading=h, spread=spread, sigma=sigma, chop=chop, fade=fade, patch=patch, draw=draw, dens=dens) for i, h in enumerate(heads)]

# patch = how unevenly the ripples of a band are spread (gusts, bunching on longer waves)
# dens = how much finer than the others the band's plane is laid out (its texels are the limit)
LAYERS = (
    # The wind sea runs toward the camera and to the right (about +28 degrees), so its crests cross the picture at a
    # slant; the two swells come from elsewhere.
    # ripples of 5 to 16 cm are as small as a pixel from this camera: band a is drawn on the nearest water only,
    # and beyond that its roughness widens the glint and feeds the sparkle noise instead
    _band('a', .05, .16, .085, (28,), 1.2, .25, (21, 34), .8, dens=1.5) +
    _band('b', .15, .50, .055, (2, 54), 1.6, .32, (35, 64), .6) +
    _band('c', .45, 1.5, .065, (46, 8), 2.0, .50, (61, 111), .3) +
    _band('d', 1.4, 4.5, .052, (12, 48), 2.0, .55, (107, 192)) +
    _band('e', 4.2, 14., .045, (42, 6), 2.2, .50, (185, 339)) +
    _band('f', 13., 45., .034, (30, -2), 2.2, .40, (326, 606)) +
    _band('g', 40., 140, .018, (-6,), 2.4, .15, (572, 1070)) +
    _band('h', 120, 500, .011, (150,), 5, .0, None)
)


# Slicks: bands of smoother water (surface films gathered by the wind) that lie along the wind and drift slowly.
# In them the ripples are damped, so the water is glassier and mirrors a lower, brighter sky.
# depth: how much of the sparkle is damped at most; ripple: how much of that the ripples drawn on the near water get;
# lift: 8-bit levels of the finished slope buffer
SLICK = dict(tile=300., along=28., stretch=5., cover=.36, depth=.75, ripple=.8, lift=3., reach=2000., speed=.25, seed=77)


EXPOSURE = 1.1


def tonemap(x):
    """linear scene-referred -> display-encoded sRGB (ACES fit, same as the sky previews)."""
    import numpy as np
    x = np.clip(x, 0, None) * EXPOSURE
    y = np.clip(x * (2.51 * x + .03) / (x * (2.43 * x + .59) + .14), 0, 1)
    return np.where(y < .0031308, 12.92 * y, 1.055 * y ** (1 / 2.4) - .055)
