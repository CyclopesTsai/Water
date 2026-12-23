"""Builds index.html and style.css, plus the lookup images of the water shader in textures/.

    .venv/bin/python tools/sky.py       # sky radiance and the visible sky  -> build/sky/   (minutes)
    .venv/bin/python tools/bake.py      # wave slope textures               -> textures/
    .venv/bin/python tools/build.py     # page, filter and lookup images

How the page works: every wave texture is one 3D plane on the water that carries slope *data*, not colour.
The planes are averaged by an opacity chain; grey planes on the water remove the fine bands with distance.
One SVG filter on the flattened sea then turns the summed slope field into water, per device pixel:
reflection of the sky through a lookup table, body colour, and the sun's glitter.

Buffer convention (after the opacity chain): R = .5 + ENC * cross slope, G = B = .5 + ENC * slope toward viewer."""
import json
import math
import sys
import numpy as np
from PIL import Image
from pathlib import Path
from scipy.ndimage import zoom
from scene import *
import skymodel

ROOT = Path(__file__).resolve().parent.parent
TEX = ROOT / 'textures'
SKY = ROOT / 'build' / 'sky'
META = json.load(open(ROOT / 'build' / 'waves.json'))
OPT = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
SUNJ = json.load(open(SKY / 'sun.json'))

WS = 360.                         # widest layout (vh)
VARIANTS = OPT.get('variants', [100, 180, 240, 360])   # widths of the sea element, picked by aspect ratio
DX = {100: 20.}                   # portrait: shift the lens so the glitter path stays in the frame (vh)
WP = 180.                         # width covered by the wave planes at --ws: 1 (vh)
PPV = 3                           # filter image pixels per vh
TW = 25.6 / OPT.get('res', 1.)    # local width of one texture tile (vh): 512 texels -> 256 CSS px at 1000 px tall
AN = OPT.get('an', 1.)            # raster pitch of the planes along the view axis, relative to across it
REF_F_PX = F * 10 * 2             # focal length in device px on the reference display (1000 px tall, dpr 2)
D0 = F * H / SEA                  # distance (vh) at the bottom edge of the sea element
KV = .6                           # gain of the bias image inside the filter
GMAX, K2 = 2.6, .3                # largest glint gain; gain = K2 + K1 * image, so the 8 bits are spent where gains are small
K1 = GMAX / .8225 - K2
KW = 6.                           # gain of the glint-width image
RHO = .1                          # radius of the glint lobe tables (buffer units)
SIG_M = OPT.get('micro', .018)    # rms slope per axis of ripples shorter than the finest texture
E_SUN = np.array(SUNJ['sun_irradiance_sea_level']) * OPT.get('sun', .75)   # direct sun irradiance, sky-radiance units
WATER = np.array(OPT.get('water', [.004, .017, .028]))
HAZE_M = OPT.get('haze', 7500.)  # aerial perspective e-folding distance (m)
HORIZON_M = 3570 * math.sqrt(CAM_M)   # distance of the geometric horizon

for L in LAYERS:
    L.update(META[L['name']])
SUMS = sum(L['sigma'] for L in LAYERS)
ENC = STD / SUMS                  # buffer units per radian of slope
GI = 1.5 * ENC                    # table index units per radian of reflected elevation
print(f'ENC {ENC:.3f}/rad; reflection table spans {math.degrees(1 / GI):.0f} deg, {math.degrees(1 / 255 / GI):.2f} deg per entry')

BANDS = []
for L in LAYERS:
    if not BANDS or BANDS[-1]['key'] != L['band']:
        ds, de = L['fade'] or (1e9, 2e9)
        BANDS.append(dict(key=L['band'], layers=[], ds=ds, de=de, fade=L['fade'], draw=L['draw']))
    BANDS[-1]['layers'].append(L)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def fresnel(psi):
    """unpolarised Fresnel reflectance of water for grazing angle psi (radians from the surface)."""
    n = 1.34
    ci = np.clip(np.sin(psi), 1e-4, 1)
    st = np.sqrt(1 - ci * ci) / n
    ct = np.sqrt(1 - st * st)
    rs = ((ci - n * ct) / (ci + n * ct)) ** 2
    rp = ((n * ci - ct) / (n * ci + ct)) ** 2
    return .5 * (rs + rp)


def vignette(x, y):
    """lens falloff (linear light) at x vh right of centre, y vh below the horizon."""
    r = np.hypot(x, y - (50 - HORIZON))
    return 1 - OPT.get('vig', .22) * smoothstep(45, 135, r)


LENS_C = np.array([255, 241, 216]) / 255


def lens(X, Y):
    """veiling glare of a sun just outside the frame: how much of the picture gives way to a warm white, at x vh right
    of centre and y vh below the horizon. It is part of the lookup images of sky and sea, so it costs no layer."""
    r = np.hypot(X - F * math.tan(SUN_AZ), Y + F * math.tan(SUN_EL) / math.cos(SUN_AZ))
    return OPT.get('lens', 1.) * np.interp(r, [0, 55, 120], [.122, .051, 0])[..., None]


def burn(X, Y):
    """next to the sun the glare burns the picture out to plain white, as it does on any sensor"""
    r = np.hypot(X - F * math.tan(SUN_AZ), Y + F * math.tan(SUN_EL) / math.cos(SUN_AZ))
    return OPT.get('burn', 1.) * (1 - smoothstep(OPT.get('burn0', 9.), OPT.get('burn1', 62.), r))[..., None]


def veiled(img, X, Y):
    a = lens(X, Y)
    while a.ndim < img.ndim:
        a = a[..., None, :]
    b = burn(X, Y)
    while b.ndim < img.ndim:
        b = b[..., None, :]
    img = img * (1 - a) + LENS_C * a
    return img * (1 - b) + b


def grid(nx=int(WS * PPV), ny=int(SEA * PPV)):
    xs = (np.arange(nx) + .5) / nx * WS - WS / 2
    ys = (np.arange(ny) + .5) / ny * SEA
    X, Y = np.meshgrid(xs, ys)
    az = np.arctan2(X, F)
    th = np.arctan2(Y, np.hypot(F, X))
    dist = np.minimum(CAM_M / np.tan(th), HORIZON_M)               # metres along the water
    return X, Y, az, th, dist


PPC = OPT.get('ppc', 12.)         # pixels of the filtered surface per cqh that the variance split is worked out for
KN = .5                           # gain of the sparkle noise inside the filter
_D = np.geomspace(4., HORIZON_M, 160)


def _pixel_share(L):
    """share of a layer's along and cross slope variance that survives averaging over one pixel's footprint on
    the water, at every distance of _D: what a pixel can still show of this layer."""
    lam = np.geomspace(L['lmin'], L['lmax'], 24)[:, None, None]
    dl = np.radians(np.linspace(-150, 150, 61))[None, :, None]
    wgt = np.clip(np.cos(dl / 2), 0, None) ** (4 * L['spread'])
    phi = math.radians(L['heading']) + dl
    rho = np.hypot(_D, CAM_M)[None, None, :]
    wd = rho / (F * PPC)                                   # footprint across the view axis (m)
    ln = wd * rho / CAM_M                                  # and along it
    att = np.sinc(np.cos(phi) * ln / lam) ** 2 * np.sinc(np.sin(phi) * wd / lam) ** 2
    wa, wc = wgt * np.cos(phi) ** 2, wgt * np.sin(phi) ** 2
    return (wa * att).mean(0).sum(0) / wa.sum(), (wc * att).mean(0).sum(0) / wc.sum()


def _split():
    """slope variance at every distance of _D, along and cross: drawn by the wave planes, of pixel size but not
    drawn (it becomes the sparkle noise), and smaller than a pixel (it widens the glint and blurs the reflection)."""
    z = lambda: np.zeros(len(_D))
    ra, rc, ja, jc = z(), z(), z(), z()
    ua, uc = z() + SIG_M ** 2, z() + SIG_M ** 2
    for B in BANDS:
        v = np.clip((B['de'] - _D) / (B['de'] - B['ds']), 0, 1) ** 2 if B['draw'] else 0.
        for L in B['layers']:
            sa, sc = (L['sigma'] * L['fy']) ** 2, (L['sigma'] * L['fx']) ** 2
            ka, kc = _pixel_share(L)
            ra += sa * ka * v; rc += sc * kc * v
            ja += sa * ka * (1 - v); jc += sc * kc * (1 - v)
            ua += sa * (1 - ka); uc += sc * (1 - kc)
    return ra, rc, ja, jc, ua, uc


_SPLIT = None


def split(dist):
    global _SPLIT
    if _SPLIT is None:
        _SPLIT = _split()
    return [np.interp(np.log(dist), np.log(_D), t) for t in _SPLIT]


def variances(dist):
    """slope variance (along, cross) at a ground distance: what each pixel carries (drawn waves and sparkle noise)
    and what is too fine for a pixel."""
    ra, rc, ja, jc, ua, uc = split(dist)
    return ra + ja, rc + jc, ua, uc


# ---------------------------------------------------------------- shading model
def radiance(az, psi, er, dist):
    """linear radiance of a facet seen at grazing angle psi that mirrors sky elevation er."""
    Fr = fresnel(np.clip(psi, .004, None))[..., None]
    up = skymodel.sky(az, np.clip(er, 0, None))
    # the aureole right around the sun is not separable in (azimuth, elevation): it is drawn by the glint lobe instead
    lum = up @ np.array([.2126, .7152, .0722])
    cap = OPT.get('skycap', .7)
    up = up * (np.where(lum > cap / 2, cap / 2 + cap / 2 * (1 - np.exp(-(lum - cap / 2) / (cap / 2))), lum) / lum)[..., None]
    # facets mirroring directions below the horizon see other waves: darker, bluish
    seaself = skymodel.sky(az, np.full_like(er, math.radians(3))) * .5 + WATER
    k = smoothstep(0, -math.radians(5), er)[..., None]
    refl = up * (1 - k) + seaself * k
    # light leaving the water: stronger on steep faces turned to the viewer (thin, backlit)
    sss = WATER + np.array([.005, .024, .027]) * OPT.get('sss', .8) * smoothstep(.2, .8, psi)[..., None]
    L = Fr * refl + (1 - Fr) * sss
    hz = (1 - np.exp(-dist / HAZE_M))[..., None]
    L = L * (1 - hz) + skymodel.sky(az, np.full_like(er, math.radians(.3))) * hz
    return L * vignette(F * np.tan(az), F * np.tan(np.arctan(dist * 0 + CAM_M / np.maximum(dist, 1)) ) / np.cos(az))[..., None]


M_P3 = np.array([[.8225, .1774, 0], [.0332, .9669, 0], [.0171, .0724, .9108]])     # linear sRGB -> linear Display P3
eotf = lambda v: np.where(v <= .04045, v / 12.92, ((np.clip(v, 0, None) + .055) / 1.055) ** 2.4)
oetf = lambda v: np.where(v <= .0031308, 12.92 * v, 1.055 * np.clip(v, 1e-9, None) ** (1 / 2.4) - .055)
to_p3 = lambda v: np.clip(oetf(eotf(np.asarray(v, float)) @ M_P3.T), 0, 1)      # what the browser does to an sRGB image on a P3 display
from_p3 = lambda v: np.clip(oetf(eotf(np.asarray(v, float)) @ np.linalg.inv(M_P3).T), 0, 1)


def save_crops(name, img):
    for w in VARIANTS:
        n = int(round(img.shape[1] * w / WS / 2))
        c = img.shape[1] // 2 - int(round(DX.get(w, 0) / WS * img.shape[1]))
        Image.fromarray(img[:, c - n:c + n]).save(TEX / f'{name}{w}.png')


def fit():
    """E(x, y, r) ~ a(x, y) * A(r) + b(x, y): A is the feComponentTransfer table over the reflected
    elevation r, a and b come from one RGBA overlay image (alpha = 1 - a, premultiplied colour = b).
    E is averaged over the unresolved slopes of each row (visible facets only)."""
    nx, ny, nr = 72, int(SEA * PPV), 256            # a row per row of the lookup images: the haze rises within the last one or two under the horizon
    X, Y, az, th, dist = grid(nx, ny)
    er = SUN_EL + (np.arange(nr) / 255 - .5) / GI
    ra, rc, ua, uc = variances(dist)
    AZ, TH, DI, R0 = az[..., None], th[..., None], dist[..., None], er[None, None, :]
    # faces turned away from the viewer level off smoothly instead of running into the end of the table
    lo, sl = OPT.get('erlo', -.14), .06
    R = lo + sl * np.logaddexp(0, (R0 - lo) / sl)
    su = np.sqrt(ua)[..., None]
    E = 0.; W = 0.
    for t in np.linspace(-2.6, 2.6, 11):
        d = su * t
        psi = .015 + .02 * np.logaddexp(0, ((TH + R0) / 2 + d - .015) / .02)
        w = math.exp(-t * t / 2) * np.clip(np.sin(psi), 0, None)
        shape = np.broadcast_shapes(AZ.shape, R.shape)
        E = E + w[..., None] * radiance(np.broadcast_to(AZ, shape), psi, R + 2 * d, np.broadcast_to(DI, shape))
        W = W + w
    E = tonemap(E / np.maximum(W, 1e-6)[..., None])                              # ny, nx, nr, 3
    # veiling glare of the lens around the glitter path: mean glint coverage, blurred wide
    from scipy.ndimage import gaussian_filter
    sa, sc_ = ra + ua, rc + uc
    psi_s = (th + SUN_EL) / 2
    amp = fresnel(psi_s) * E_SUN.mean() / (4 * np.sin(psi_s)) / (2 * math.pi * np.sqrt(sa * sc_)) * np.exp(-dist / HAZE_M)
    bst = np.cos(th) * (SUN_AZ - az) / (math.sin(SUN_EL) + np.sin(th))
    cover = 1 - np.exp(-amp * np.exp(-(((SUN_EL - th) / 2) ** 2 / (2 * sa) + bst ** 2 / (2 * sc_))))
    veil = gaussian_filter(np.pad(cover, ((40, 0), (0, 0)), mode='edge'), (ny / SEA * 5, nx / WS * 5))[40:]
    veil += .5 * gaussian_filter(np.pad(cover, ((40, 0), (0, 0)), mode='edge'), (ny / SEA * 18, nx / WS * 18))[40:]
    E = np.clip(E + OPT.get('veil', .02) * veil[:, :, None, None] * np.array([1., .95, .86]), 0, 1)
    # a sensor loses colour as it nears its limit: the bright sheen beside the glitter is silver, not the sky's cream
    lum = (E * np.array([.2126, .7152, .0722])).sum(-1, keepdims=True)
    E = E + (lum - E) * OPT.get('silver', .6) * smoothstep(.25, .8, lum)
    E = veiled(E, X, Y)
    # how likely each resolved reflected elevation is on a row
    sr = np.maximum(2 * np.sqrt(ra), .05)[..., None]
    wr = np.exp(-((R0 - TH) / sr) ** 2 / 2) * np.clip((TH + R0) / 2, 0, None) + 2e-3 * (W > 1e-6)
    wr = wr / wr.sum(2, keepdims=True)
    def als(E):
        a = np.ones((ny, nx, 3)); b = np.zeros((ny, nx, 3))
        for it in range(40):
            num = (wr[..., None] * a[:, :, None, :] * (E - b[:, :, None, :])).sum((0, 1))
            den = (wr[..., None] * (a ** 2)[:, :, None, :]).sum((0, 1)) + 1e-9
            A = np.clip(num / den, 0, 1)                                         # nr, 3
            Am = (wr[..., None] * A).sum(2, keepdims=True)
            Em = (wr[..., None] * E).sum(2, keepdims=True)
            cov = (wr[..., None] * (E - Em) * (A - Am)).sum(2)
            var = (wr[..., None] * (A - Am) ** 2).sum(2) + 1e-9
            a = np.clip(cov / var, .02, None)
            sc = a.max((0, 1)); a /= sc; A = np.clip(A * sc, 0, 1)
            Am = (wr[..., None] * A).sum(2, keepdims=True)
            b = np.clip(Em[:, :, 0] - a * Am[:, :, 0], 0, 1)
        err = np.sqrt((wr[..., None] * (E - a[:, :, None, :] * A - b[:, :, None, :]) ** 2).sum(2).mean())
        return A, a, b, err

    out = {}
    rng = np.random.default_rng(5)
    for gm in ('', 'p'):
        # the P3 variant is fitted to the P3 encoding of the same colours; its images are stored so that the
        # browser's sRGB -> P3 conversion of them gives the fitted numbers
        A, a, b, err = als(to_p3(E) if gm else E)
        print(f'reflection fit{gm or " "} rms error {err * 255:.2f} levels; a {a.min():.2f}..{a.max():.2f}')
        for name, v in (('ova', a), ('ovb', b)):
            img = zoom(from_p3(v) if gm else v, (SEA * PPV / ny, WS * PPV / nx, 1), order=1, mode='nearest')
            img = img * 255 + rng.random(img.shape) - rng.random(img.shape)
            save_crops(name + gm, np.clip(img + .5, 0, 255).astype(np.uint8))
        out[gm] = A
    print('LUT', [(round(math.degrees(er[i])), [round(float(v), 2) for v in out[''][i]]) for i in range(0, 256, 24)])
    return out


def bias_images():
    X, Y, az, th, dist = grid()
    rng = np.random.default_rng(3)
    dith = lambda v: np.clip(v * 255 + .5, 0, 255).astype(np.uint8)     # no dither: the per-pixel noise of the filter hides the steps
    # V: moves the mirror-the-sun slope to mid-gray in R (cross) and G/B (along)
    sden = math.sin(SUN_EL) + np.sin(th)
    bstar = np.cos(th) * (SUN_AZ - az) / sden
    r = .5 - ENC * bstar / KV
    g = .5 + ENC * (th - SUN_EL) / 2 / KV
    save_crops('bias', dith(np.stack([r, g, g], -1)))
    # P3 displays: store what the browser's sRGB -> P3 conversion turns into .5 + M (v - .5), so the whole
    # slope buffer arrives as one linear mix that the filter matrix undoes
    save_crops('biasp', dith(from_p3(np.clip(.5 + (np.stack([r, g, g], -1) - .5) @ M_P3.T, 0, 1))))
    # W: per-pixel gain so the fixed lobe table matches the local glitter footprint
    ra, rc, ua, uc = variances(dist)
    psi = (th + SUN_EL) / 2
    amp = fresnel(psi) * E_SUN.mean() / (4 * np.sin(psi)) / (2 * math.pi * np.sqrt(ua * uc))
    amp = amp * np.exp(-dist / HAZE_M)
    t = np.sqrt(2 * np.log(np.maximum(amp / .35, 1.0001)))
    rhalf = RHO * math.sqrt(.35)
    gr = np.clip(rhalf / (ENC * np.sqrt(uc) * t + 1e-6), K2, GMAX)
    ga = np.clip(rhalf / (ENC * np.sqrt(ua) * t + 1e-6), K2, GMAX)
    dith = lambda v: np.clip(v * 255 + .5, 0, 255).astype(np.uint8)
    enc = lambda v: np.clip((v - K2) / K1, 0, 1)
    print(f'glint gain cross {gr.min():.2f}..{gr.max():.2f}, along {ga.min():.2f}..{ga.max():.2f}; amp {amp.min():.1f}..{amp.max():.0f}')
    save_crops('gain', dith(enc(np.stack([gr, ga, ga], -1))))
    # P3 displays: the browser converts the image, and the cross-slope channel arrives scaled by M_P3[0, 0]
    save_crops('gainp', dith(from_p3(enc(np.stack([gr / M_P3[0, 0], ga / M_P3[1, 1], ga / M_P3[1, 1]], -1)))))


def lip_image():
    """the clear sky right at the horizon, for the strip that melts the last pixels of sea into it."""
    v = np.load(SKY / 'view_clear.npy')                           # x -220..220, y 48..-2 vh
    ppv = v.shape[1] / 440
    v = v[int(round(46 * ppv)):]                                  # y 2..-2
    X, Y = np.meshgrid((np.arange(v.shape[1]) + .5) / ppv - 220, -(2 - (np.arange(v.shape[0]) + .5) / ppv))
    img = veiled(np.clip(tonemap(v * vignette(X, Y)[..., None]) + glare(X, Y), 0, 1), X, Y)
    Image.fromarray(np.clip(img * 255 + .5, 0, 255).astype(np.uint8)).save(TEX / 'skylip.webp', quality=95, method=6)


def glare(X, Y):
    """veiling glare where the glitter path meets the horizon (display units; Y = vh below the horizon)."""
    xs = F * math.tan(SUN_AZ)
    return OPT.get('glare', .07) * (np.exp(-((X - xs) / 24) ** 2 / 2 - (np.clip(-Y, 0, None) / 6) ** 2 / 2))[..., None] * np.array([1., .93, .8])


# ---------------------------------------------------------------- the moving cloud
# The cirrus is a sheet of optical depth 9.5 km up (tools/clouds.py). Ceiling planes carry one repeating tile of it
# across the sky, so perspective gives the motion: fast overhead, slow and squashed toward the horizon. A filter
# turns the optical depth into light with tables that depend on where in the sky the pixel is, so a cloud
# brightens as it nears the sun and thickens toward the horizon.
CLJ = json.load(open(ROOT / 'build' / 'clouds' / 'clouds.json'))
SKY_BELOW = 0.                    # the sky reaches this far under the sea (cqh)
SKH = HORIZON + SKY_BELOW         # height of the sky strip
SPARTS = 4                        # the cloud buffer and three lookup images, stacked
GK = 2.4                          # largest gain from vertical to slant optical depth
WIND = OPT.get('wind', 55.)       # speed of the cloud sheet, m/s (a jet stream)
RATE = OPT.get('cloudrate', 5.)   # the clouds run this many times faster than real time: at their true speed a cirrus sheet takes a minute to show it moves
# the sheet moves toward this azimuth: 15 degrees off the direction its streaks trail in, so they do not just slide along themselves
DRIFT = OPT.get('drift', CLJ['drift_az'] - 15.)
START = OPT.get('start', 0.)      # the page opens this many seconds into the drift: picks the opening sky
TILT = OPT.get('cloudtilt', 1.)   # the ceiling dips this many degrees toward the horizon: stands in for the Earth's curve
# the ceiling planes: far edge (km), squash along the view, image, its texels across the tile
SLABS = OPT.get('slabs', [(473., 8, 'cloudf.webp', 4096), (236., 6, 'cloudf.webp', 4096), (120., 2, 'cloud.webp', 4096), (62., 1, 'cloud.webp', 4096)])
SLAB_NEAR, SLAB_LAP = 31., .05


def cloud_fit():
    """E(x, y, t) ~ b(x, y) + a(x, y) * A(t): t = slant optical depth (table index ~ sqrt), b the clear sky.
    Writes the images (b, a and the vertical-to-slant gain) and returns the tables and the scale of a."""
    d = np.load(ROOT / 'build' / 'clouds' / 'light.npz')
    ry = np.flatnonzero((d['ys'] < HORIZON) & (d['ys'] > -SKY_BELOW))
    rx = np.flatnonzero(np.abs(d['xs']) < WS / 2)
    L, mu, taus = d['L'][ry][:, rx], d['mu'][ry][:, rx], d['taus']
    X, Y = np.meshgrid(d['xs'][rx], -d['ys'][ry])
    E = veiled(np.clip(tonemap(L * vignette(X, Y)[..., None, None]) + glare(X, Y)[:, :, None, :], 0, 1), X, Y)
    nk = len(taus)
    w = np.exp(-taus / 1.2) + .05
    out = {}
    for gm in ('', 'p'):
        Eg = to_p3(E) if gm else E
        b = Eg[:, :, 0]
        D = (Eg - b[:, :, None]).reshape(-1, nk, 3)
        A = np.zeros((nk, 3)); a = np.zeros((D.shape[0], 3))
        for c in range(3):
            beta = np.abs(np.linalg.svd(D[::7, :, c] * np.sqrt(w), full_matrices=False)[2][0]) / np.sqrt(w)
            for _ in range(6):
                al = np.clip((D[:, :, c] * w * beta).sum(1) / (w * beta * beta).sum(), 0, None)
                beta = np.clip((D[:, :, c] * al[:, None]).sum(0) / (al * al).sum(), 0, None)
            A[:, c], a[:, c] = beta / beta.max(), al * beta.max()
        err = (a[:, None, :] * A[None] - D) * 255
        ak = float(a.max())
        print(f'cloud fit{gm}: rms error {np.sqrt((err ** 2 * w[None, :, None]).sum(1) / w.sum()).mean():.2f} levels; a up to {ak:.3f}')
        q = lambda v: np.clip(v * 255 + .5, 0, 255).astype(np.uint8)
        img = (a / ak).reshape(*b.shape)
        if gm:
            save_crops('cap', q(from_p3(img)))
        else:
            save_crops('ca', q(img))
            save_crops('cb', q(b))
            g = np.sqrt(CLJ['tau_max'] / (CLJ['taus_max'] * mu)) / GK
            print(f'cloud gain {g.min() * GK:.2f}..{g.max() * GK:.2f}')
            save_crops('cg', q(np.repeat(g[..., None], 3, -1)))
        out[gm] = (np.stack([np.interp(np.arange(256) / 255 * (nk - 1), np.arange(nk), A[:, c]) for c in range(3)], 1), ak)
    return out


def sky_filter_svg():
    fit_ = cloud_fit()
    sub = f'x="0" y="0" width="1" height="{1 / SPARTS}"'
    off = lambda k, res: f'<feOffset in="SourceGraphic" dy="{-k / SPARTS}" {sub} result="{res}"/>'
    out = []
    for gm in ('', 'p'):
        A, ak = fit_[gm]
        out += [f'<filter id="sky{gm}" x="0" y="0" width="1" height="1" primitiveUnits="objectBoundingBox" color-interpolation-filters="sRGB">\n  ' + '\n  '.join([
            off(1, 'G'),
            f'<feComposite in="SourceGraphic" in2="G" operator="arithmetic" k1="{GK}" {sub} result="VS"/>',
            f'<feComponentTransfer in="VS" {sub} result="R"><feFuncR type="table" tableValues="{tv(A[:, 0])}"/><feFuncG type="table" tableValues="{tv(A[:, 1])}"/><feFuncB type="table" tableValues="{tv(A[:, 2])}"/></feComponentTransfer>',
            off(2, 'OA'), off(3, 'OB'),
            f'<feComposite in="R" in2="OA" operator="arithmetic" k1="{ak:.4f}" {sub} result="RA"/>',
            f'<feComposite in="RA" in2="OB" operator="arithmetic" k2="1" k3="1" {sub} result="RB"/>',
            # the surface is cut at the window's edge on a fraction of a pixel when the stage is scaled: that column arrives
            # partly transparent, and without this it leaves the filter darkened
            f'<feComponentTransfer in="RB" {sub}><feFuncA type="linear" slope="0" intercept="1"/></feComponentTransfer>']) + '\n</filter>']
    return '\n'.join(out)


def cloud_planes():
    """The ceiling planes, far to near; all show the same field, a nearer one on top of the near end of the one behind.
    One layout pixel of a plane is the larger of a texel of the tile and a screen pixel at the plane's far
    edge (--c: screen pixels per cqh, by tiers), and far planes are squashed along the view, where a screen
    pixel covers many times more cloud than across it. Like the wave planes, every plane starts so far away
    that it is on screen at about one layout pixel per pixel there, which keeps Chromium's raster scale at
    one, and is painted only where it is needed."""
    P, H0, tg, cg = CLJ['tile_km'], CLJ['alt_km'] - CAM_M / 1000, math.tan(math.radians(TILT)), math.cos(math.radians(TILT))
    az = math.radians(DRIFT)
    vx, vy = WIND * RATE * math.sin(az), WIND * RATE * math.cos(az)   # m/s to the right, and away from the camera
    tx, ty = P * 1000 / abs(vx), P * 1000 / abs(vy)
    n = lambda v: f'{v:.5g}'
    html = ''
    for i, (zf, ky, img, texels) in enumerate(SLABS):
        zn = SLABS[i + 1][0] * (1 - SLAB_LAP) if i + 1 < len(SLABS) else SLAB_NEAR
        g0 = zf / (F * 1.02)                                      # km per cqh of layout at --s: 1 and --q: 1
        L = lambda v, ws=False: f'calc({n(v)}cqh*var(--s)/var(--q){"*var(--ws)" if ws else ""})'
        w = 2 * (WP / 2 + 20) / F * zf * 1.03 / g0
        hp = (zf - zn) / cg / g0 / ky                             # the painted part
        t = P / g0
        print(f'cloud plane {zn:4.0f}..{zf:4.0f} km: {w:6.1f} x {hp:6.1f} cqh, tile {t:6.1f} cqh, a texel is a layout pixel from {texels * g0 / P:.1f} px per cqh up')
        html += (f'<div class="cp" style="--q:max(var(--s),calc(var(--c)*{n(P / texels / g0)}));width:{L(w, True)};margin-left:{L(-w / 2, True)};'
                 f'height:calc({n(zf / cg / g0 / ky)}cqh*var(--s) - {n(zn / cg / g0 / ky)}cqh*var(--s)/var(--q));'
                 f'transform:translate3d(0,calc({n(HORIZON - H0)}cqh + {n(zf * tg)}cqh*var(--q)),calc({F}cqh - {n(zf)}cqh*var(--q))) rotateX({90 + TILT}deg) '
                 f'scale(calc({n(g0)}*var(--q)/var(--s)),calc({n(g0 * ky)}*var(--q)/var(--s)))">'
                 f'<div class="cw" style="height:{L(hp)}"><i class="cx" style="--t:{L(t)};animation:cmx {tx:.1f}s linear {-START:.0f}s infinite{" reverse" if vx > 0 else ""}">'
                 f'<i class="cy" style="--t:{L(t / ky)};animation:cmy {ty:.1f}s linear {-START:.0f}s infinite{" reverse" if vy > 0 else ""};'
                 f'background:url(textures/{img}) 50% {L((zf / cg) % P / g0 / ky)} / {L(t)} {L(t / ky)}"></i></i></div></div>\n')
    return html


def cloud_tiers():
    """--c: screen pixels per cqh, rounded down to a tier."""
    out = ''
    for dpr in (1, 1.5, 2, 3):
        rows = ''.join(f'@media (min-height: {h}px) {{ :root {{ --c: {h * dpr / 100:g}; }} }}\n' for h in (0, 500, 650, 800, 1000, 1250, 1600, 2000) if h * dpr >= 500)
        out += rows if dpr == 1 else f'@media (min-resolution: {dpr}x) {{\n{rows}}}\n'
    return out


NZW, NZH, NZT = 192, 720, 16.     # one noise tile: texels across, rows down the sea, width in cqh


def noise_image():
    """Two sheets of slope noise (R: cross, G/B: along) that slide sideways in opposite directions; the filter adds
    their mean to the slope buffer. Each row carries the slope variance that is of pixel size at its distance but
    not drawn by a wave plane, so a pixel there is lit by the sun or not, as on water seen through a lens. The
    noise never falls below the level that hides the eight-bit steps of the lookup images."""
    from scipy.ndimage import gaussian_filter1d
    rng = np.random.default_rng(99)
    y = (np.arange(NZH) + .5) / NZH * SEA
    d = np.minimum(CAM_M / (y / F), HORIZON_M)
    _, _, ja, jc, _, _ = split(d)
    sp = OPT.get('sparkle', 1.)
    floor_c = (OPT.get('jitter', 1.) + (OPT.get('jitterfar', 3.) - OPT.get('jitter', 1.)) * smoothstep(60, 500, d)) / 255
    floor_a = OPT.get('dither', 1.5) / 255
    amp = [np.hypot(ENC * np.sqrt(jc) * sp, floor_c), np.hypot(ENC * np.sqrt(ja) * sp, floor_a)]     # buffer units
    print(f'sparkle noise: cross {amp[0].min() * 255:.1f}..{amp[0].max() * 255:.1f} levels, along {amp[1].min() * 255:.1f}..{amp[1].max() * 255:.1f} levels')
    for k in (1, 2):
        ch = []
        for i in range(2):
            # facets are wider than tall on screen, and larger toward the camera
            t = (y / SEA) ** 1.3
            sx, sy = OPT.get('nzlen', .9) + 2. * t, .9 * t
            fx = np.fft.rfftfreq(NZW)
            a = np.fft.irfft(np.fft.rfft(rng.normal(size=(NZH, NZW)), axis=1) * np.exp(-2 * (math.pi * sx[:, None] * fx) ** 2), NZW, axis=1)
            lv = [gaussian_filter1d(a, s_, axis=0, mode='nearest') if s_ else a for s_ in (0, .3, .6, .9)]
            ix = np.clip(sy / .3, 0, 2.999); i0 = ix.astype(int); w = (ix - i0)[:, None]
            a = np.stack(lv)[i0, np.arange(NZH)] * (1 - w) + np.stack(lv)[i0 + 1, np.arange(NZH)] * w
            a /= a.std(1, keepdims=True)
            v = np.clip(a * (amp[i] * math.sqrt(2) / KN)[:, None], -.49, .49) * 255 + 127.5
            if i == 0:
                # a few facets in a thousand are far steeper than a Gaussian sea allows (ripples on the point of
                # breaking): single texels of strong cross slope, which only the sun's glint reads, so lone
                # sparkles flash well outside the glitter path
                hit = rng.random(v.shape) < OPT.get('stray', .0025)
                v = np.where(hit, 127.5 + rng.choice([-1, 1], v.shape) * rng.uniform(50, 124, v.shape), v)
            ch.append(v + (rng.random(v.shape) - .5))
        rgb = np.stack([np.floor(ch[0] + .5), np.floor(ch[1] + .25), np.floor(ch[1] + .75)], -1)
        Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(TEX / f'nz{k}.png', optimize=True)


def grain_image():
    """film grain as a tile of black or white pixels with a small alpha: plain alpha blending adds or removes a little light."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(31)
    n = rng.normal(size=(256, 256))
    n = n - gaussian_filter(n, 1.5, mode='wrap')
    n = n / n.std() * OPT.get('grain', 1.6)                                      # 8-bit levels at mid-gray
    a = np.clip(np.abs(n) * 2 + rng.random(n.shape) - .5, 0, 255)
    img = np.stack([np.where(n > 0, 255, 0)] * 3 + [a], -1)
    Image.fromarray(img.astype(np.uint8), 'RGBA').save(TEX / 'grain.png', optimize=True)


def tv(v):
    return ' '.join(f'{x:.4f}'.rstrip('0').rstrip('.') for x in np.clip(v, 0, 1))


PARTS = 6                                                                        # the wave buffer, four lookup images and the noise, stacked


def filter_svg():
    A = fit()
    bias_images()
    g = np.arange(256) / 255
    lobe = np.clip(1 - ((g - .5) / RHO) ** 2, 0, 1)
    u = 1 - g                                                                    # normalised squared distance
    # the sun is far brighter than white: a pixel is burnt out as soon as a fair share of it mirrors the sun, so the
    # glint has a hard edge. Half coverage at u = .35, which is what the gain image is worked out for.
    prof = 1 / (1 + np.exp((u - .35) / OPT.get('gsoft', .04)))
    prof = np.clip(prof - prof[0], 0, 1) / (prof[-1] - prof[0])                  # zero at the rim of the lobe (u = 1), one at its centre
    bloom = OPT.get('bloom', 0)                                                 # vh
    core, edge = np.array([1., 1., 1.]), np.array(OPT.get('gedge', [1., .97, .9]))   # glint colour: clipped core, warm shoulder
    out = ['<svg width="0" height="0" style="position:absolute" aria-hidden="true">']
    for wv, gm in [(w, g) for w in VARIANTS for g in ('', 'p')]:
        # on a P3 display sources and images are converted to P3 but filter constants are not
        A_, co, ed = (A['p'], to_p3(core), to_p3(edge)) if gm else (A[''], core, edge)
        qrow = lambda i: f'{co[i] - ed[i]:.4f} {co[i] - ed[i]:.4f} 0 0 {2 * ed[i] - co[i]:.4f}'
        cg = 2 / (M_P3[1, 1] + M_P3[2, 1] + M_P3[2, 2] - (M_P3[1, 0] + M_P3[2, 0]) / M_P3[0, 0] * M_P3[0, 1])
        cr = -cg * (M_P3[1, 0] + M_P3[2, 0]) / M_P3[0, 0]
        mrow = f'{1.5 * cr:.5f} {1.5 * cg:.5f} {1.5 * cg:.5f} 0 {.5 - .75 * (cr + 2 * cg):.5f}' if gm else '0 1.5 1.5 0 -1'
        # The lookup images are not filter inputs (an feImage costs Chromium two full passes a frame): they are painted
        # below the wave buffer in the same element, and an offset brings each one over it. Everything is cropped to
        # the top sixth of the element, where the buffer is.
        sub = f'x="0" y="0" width="1" height="{1 / PARTS}"'
        off = lambda k, res: f'<feOffset in="SourceGraphic" dy="{-k / PARTS}" {sub} result="{res}"/>'
        p = [off(1, 'V'), off(5, 'Z'),
             f'<feComposite in="SourceGraphic" in2="V" operator="arithmetic" k2="1" k3="{KV}" k4="{-KV / 2}" {sub} result="NV"/>',
             f'<feComposite in="NV" in2="Z" operator="arithmetic" k2="1" k3="{KN}" k4="{-KN / 2}" {sub} result="N"/>',
             f'<feColorMatrix in="N" type="matrix" values="{mrow}  {mrow}  {mrow}  0 0 0 0 1" {sub} result="GG"/>',
             f'<feComponentTransfer in="GG" {sub} result="R"><feFuncR type="table" tableValues="{tv(A_[:, 0])}"/><feFuncG type="table" tableValues="{tv(A_[:, 1])}"/><feFuncB type="table" tableValues="{tv(A_[:, 2])}"/></feComponentTransfer>',
             off(2, 'OA'), off(3, 'OB'),
             f'<feComposite in="R" in2="OA" operator="arithmetic" k1="1" {sub} result="RA"/>',
             f'<feComposite in="RA" in2="OB" operator="arithmetic" k2="1" k3="1" {sub} result="RB"/>']
        merge = ['RB']
        if OPT.get('glint', True):
            p += [off(4, 'W'),
                  f'<feComposite in="N" in2="W" operator="arithmetic" k1="{K1:.4f}" k2="{K2}" k3="{-K1 / 2:.4f}" k4="{.5 - K2 / 2}" {sub} result="NW"/>',
                  f'<feComponentTransfer in="NW" {sub} result="P"><feFuncR type="table" tableValues="{tv(lobe)}"/><feFuncG type="table" tableValues="{tv(lobe)}"/></feComponentTransfer>',
                  f'<feColorMatrix in="P" type="matrix" values="{qrow(0)}  {qrow(1)}  {qrow(2)}  1 1 0 0 -1" {sub} result="Q"/>',
                  f'<feComponentTransfer in="Q" {sub} result="GL"><feFuncA type="table" tableValues="{tv(prof)}"/></feComponentTransfer>']
            if bloom > 0:
                p += [f'<feGaussianBlur in="GL" stdDeviation="{bloom / wv:.5f} {bloom / SEA / PARTS:.5f}" {sub} result="GB"/>']; merge += ['GB']
            merge += ['GL']
        p += [f'<feMerge {sub}>' + ''.join(f'<feMergeNode in="{m}"/>' for m in merge) + '</feMerge>']
        out += [f'<filter id="sea{wv}{gm}" x="0" y="0" width="1" height="1" primitiveUnits="objectBoundingBox" color-interpolation-filters="sRGB">\n  '
                + '\n  '.join(p) + '\n</filter>']
    return '\n'.join(out) + '\n</svg>'


# ---------------------------------------------------------------- wave planes
def L_(v):
    """a length that follows the two layout knobs: --ws widens the planes, --r lowers their raster density."""
    return f'calc({v:.4f}cqh/var(--r))'


def wave_plane(w, dfar, dn, kx, ky, inner, fine=False):
    """A wave plane. Chromium rasters a layer that is seen in perspective at the scale of its first pixel, rounded to
    a whole number and never below one, so the far edge (the origin) is kept far enough away for that to round to
    one: kx * F on a plain screen, further when the stage is scaled up (--s) or the plane is laid out coarser (--r)."""
    d = f'max({dfar:.2f}, {kx * F * 1.02:.2f} * var(--s) * var(--r))'
    # the finest ripples are laid out finer than the rest where memory allows (--ra is --r divided by --k)
    return (f'<div class="p" style="{"--r:var(--ra);" if fine else ""}width:calc({w:.3f}cqh*var(--ws)/var(--r));height:calc(({d} - {dn:.2f}) * {1 / ky:.6f}cqh / var(--r));margin-left:calc({-w / 2:.3f}cqh*var(--ws)/var(--r));'
            f'transform:translate3d(0,{H}cqh,calc(({F} - {d}) * 1cqh)) rotateX(90deg) scale(calc({kx:.5f}*var(--r)),calc({ky:.5f}*var(--r)))">{inner}</div>\n')


QU = 20                           # the strips the filters read are whole multiples of this many cqh (see --q)
assert SEA % QU == 0 and SKH % QU == 0 and all(w % QU == 0 for w in VARIANTS)


def build():
    wq = lambda w: f'calc(var(--q) * {w // QU})'
    css = f'''
* {{ box-sizing: border-box; margin: 0; }}
:root {{ --w: {wq(180)}; --ws: 1; --r: 1; --k: 1.5; --ra: calc(var(--r) / var(--k)); --s: 1; --dx: 0; --f: url(#sea180); --iv: url(textures/bias180.png); --ia: url(textures/ova180.png); --ib: url(textures/ovb180.png); --iw: url(textures/gain180.png); }}
@media (min-aspect-ratio: 181/100) {{ :root {{ --w: {wq(240)}; --ws: 1.334; --f: url(#sea240); --iv: url(textures/bias240.png); --ia: url(textures/ova240.png); --ib: url(textures/ovb240.png); --iw: url(textures/gain240.png); }} }}
@media (min-aspect-ratio: 241/100) {{ :root {{ --w: {wq(360)}; --ws: 2; --f: url(#sea360); --iv: url(textures/bias360.png); --ia: url(textures/ova360.png); --ib: url(textures/ovb360.png); --iw: url(textures/gain360.png); }} }}
@media (max-aspect-ratio: 1/1) {{ :root {{ --w: {wq(100)}; --ws: .96; --dx: 20; --f: url(#sea100); --iv: url(textures/bias100.png); --ia: url(textures/ova100.png); --ib: url(textures/ovb100.png); --iw: url(textures/gain100.png); }} }}
@media (color-gamut: p3) {{
  :root {{ --f: url(#sea180p); --iv: url(textures/biasp180.png); --ia: url(textures/ovap180.png); --ib: url(textures/ovbp180.png); --iw: url(textures/gainp180.png); }}
  @media (min-aspect-ratio: 181/100) {{ :root {{ --f: url(#sea240p); --iv: url(textures/biasp240.png); --ia: url(textures/ovap240.png); --ib: url(textures/ovbp240.png); --iw: url(textures/gainp240.png); }} }}
  @media (min-aspect-ratio: 241/100) {{ :root {{ --f: url(#sea360p); --iv: url(textures/biasp360.png); --ia: url(textures/ovap360.png); --ib: url(textures/ovbp360.png); --iw: url(textures/gainp360.png); }} }}
  @media (max-aspect-ratio: 1/1) {{ :root {{ --f: url(#sea100p); --iv: url(textures/biasp100.png); --ia: url(textures/ovap100.png); --ib: url(textures/ovbp100.png); --iw: url(textures/gainp100.png); }} }}
}}
/* --q: {QU}cqh, rounded up to a whole pixel. The strips of .sk and .sea are whole multiples of it wide and tall, and
   start on a whole pixel: only then does Chromium keep a lookup image that is alone in its layer at the image's own
   size and let the GPU stretch it, instead of storing it stretched (tens of megabytes on a large screen). The
   strips come out up to a pixel in {QU} cqh larger than the scene they are drawn for. */
:root {{ --q: {QU}cqh; }}
@supports (width: round(up, 1px, 1px)) {{ :root {{ --q: round(up, {QU}cqh, 1px); }} }}
/* --c: screen pixels per cqh, by tiers: the cloud planes are laid out no finer than the cloud texture */
:root {{ --c: 5; }}
{cloud_tiers()}/* the sky's filter and lookup images */
:root {{ --jf: url(#sky); --ja: url(textures/ca180.png); --jb: url(textures/cb180.png); --jg: url(textures/cg180.png); }}
@media (min-aspect-ratio: 181/100) {{ :root {{ --ja: url(textures/ca240.png); --jb: url(textures/cb240.png); --jg: url(textures/cg240.png); }} }}
@media (min-aspect-ratio: 241/100) {{ :root {{ --ja: url(textures/ca360.png); --jb: url(textures/cb360.png); --jg: url(textures/cg360.png); }} }}
@media (max-aspect-ratio: 1/1) {{ :root {{ --ja: url(textures/ca100.png); --jb: url(textures/cb100.png); --jg: url(textures/cg100.png); }} }}
@media (color-gamut: p3) {{
  :root {{ --jf: url(#skyp); --ja: url(textures/cap180.png); }}
  @media (min-aspect-ratio: 181/100) {{ :root {{ --ja: url(textures/cap240.png); }} }}
  @media (min-aspect-ratio: 241/100) {{ :root {{ --ja: url(textures/cap360.png); }} }}
  @media (max-aspect-ratio: 1/1) {{ :root {{ --ja: url(textures/cap100.png); }} }}
}}
/* --r lays the wave planes out coarser on tall windows, and --s (see .stage) computes the sea below the screen's
   resolution on dense ones: together they keep the tile memory of the planes under Chromium's 512 MB budget, past
   which layers stop being drawn. The tiers are measured, not derived. */
@media (min-height: 1250px) {{ :root {{ --r: 1.5; --k: 1.25; }} }}
@media (min-height: 1700px) {{ :root {{ --r: 3; }} }}
@media (min-resolution: 1.5x) {{
  :root {{ --s: 1.5; }}
  @media (min-height: 1000px) {{ :root {{ --r: 1.25; }} }}
  @media (min-height: 1200px) {{ :root {{ --r: 1.5; --k: 1.25; }} }}
  @media (min-height: 1300px) {{ :root {{ --r: 2; }} }}
  @media (min-height: 1700px) {{ :root {{ --r: 2.6; }} }}
}}
@media (min-height: 1250px) and (min-aspect-ratio: 2.2) {{ :root {{ --k: 1; }} }}
@media (min-resolution: 2.5x) {{ :root {{ --s: 2.25; --r: 1.5; --k: 1; }} }}
/* no painted page background (it would take a screen of tile memory): the dark colour scheme gives a dark backdrop */
:root {{ color-scheme: dark; }}
html, body {{ height: 100%; overflow: hidden; }}
/* The filter runs once per pixel of the sea, so on dense screens the sea is laid out --s times smaller and scaled
   back up: lengths inside .stage are in cqh (1% of its height). A perspective with a minute tilt in a preserve-3d context makes
   Chromium keep the filtered surface at the layout resolution instead of re-rendering it at the scaled-up size
   (the tilt moves nothing by more than a hundredth of a pixel). */
.stage {{ position: absolute; left: 0; top: 0; width: calc(100vw / var(--s)); height: calc(100vh / var(--s)); container-type: size;
  transform-origin: 0 0; transform-style: preserve-3d; transform: perspective(100000px) rotateX(.01deg) scale(var(--s)); }}
/* .sk is what the sky's filter reads: the cloud buffer on top (optical depth, drawn by the ceiling planes; the
   only part the filter outputs), and below it the slant gain, the cloud light and the clear sky */
.sk {{ position: absolute; left: calc(50% - var(--w) / 2); width: var(--w); top: 0; height: calc(var(--q) * {int(SKH) // QU * SPARTS}); filter: var(--jf); }}
@supports (width: round(up, 1px, 1px)) {{ .sk, .sea {{ left: round(calc(50cqw - var(--w) / 2), 1px); }} .sea {{ top: round({HORIZON}cqh, 1px); }} }}
.cb {{ position: absolute; left: 0; top: 0; width: 100%; height: calc(var(--q) * {int(SKH) // QU}); overflow: hidden;
  background: #000; perspective: {F}cqh; perspective-origin: calc(50% + var(--dx) * 1cqh) {HORIZON}cqh; }}
.cg, .ca, .cc, .cn {{ position: absolute; left: 0; width: 100%; height: calc(var(--q) * {int(SKH) // QU}); }}
.cg, .ca, .cc {{ background: 0 0 / 100% 100% no-repeat; will-change: transform; }}
.cg {{ top: calc(var(--q) * {int(SKH) // QU}); background-image: var(--jg); }}
.ca {{ top: calc(var(--q) * {2 * int(SKH) // QU}); background-image: var(--ja); }}
.cc, .cn {{ top: calc(var(--q) * {3 * int(SKH) // QU}); }}
.cc {{ background-image: var(--jb); }}
.cp {{ position: absolute; left: calc(50% + var(--dx) * 1cqh); top: 0; transform-origin: 50% 0; }}
.cw {{ position: absolute; left: 0; right: 0; bottom: 0; overflow: hidden; }}
.cx, .cy {{ position: absolute; display: block; will-change: transform; }}
.cx {{ inset: 0 calc(-1 * var(--t)) 0 0; }}
.cy {{ inset: calc(-1 * var(--t)) 0 0 0; }}
@keyframes cmx {{ to {{ transform: translate3d(calc(-1 * var(--t)), 0, 0); }} }}
@keyframes cmy {{ to {{ transform: translate3d(0, var(--t), 0); }} }}
/* .sea is what the filter reads: the wave buffer on top (the only part the filter outputs, and the only part on
   screen), and below it the four lookup images and the noise the filter combines it with */
.sea {{ position: absolute; left: calc(50% - var(--w) / 2); width: var(--w); top: {HORIZON}cqh; height: calc(var(--q) * {int(SEA) // QU * PARTS}); filter: var(--f); }}
.buf {{ position: absolute; left: 0; top: 0; width: 100%; height: calc(var(--q) * {int(SEA) // QU}); overflow: hidden;
  background: #808080; perspective: {F}cqh; perspective-origin: calc(50% + var(--dx) * 1cqh) 0; }}
.fv, .fa, .fb, .fw {{ position: absolute; left: 0; width: 100%; height: calc(var(--q) * {int(SEA) // QU}); background: 0 0 / 100% 100% no-repeat; will-change: transform; }}
.fv {{ top: calc(var(--q) * {int(SEA) // QU}); background-image: var(--iv); }}
.fa {{ top: calc(var(--q) * {2 * int(SEA) // QU}); background-image: var(--ia); }}
.fb {{ top: calc(var(--q) * {3 * int(SEA) // QU}); background-image: var(--ib); }}
.fw {{ top: calc(var(--q) * {4 * int(SEA) // QU}); background-image: var(--iw); }}
/* the sparkle noise: two sheets sliding past each other, so the pattern never stands still and never drifts */
.fn {{ position: absolute; left: 0; top: calc(var(--q) * {5 * int(SEA) // QU}); width: 100%; height: calc(var(--q) * {int(SEA) // QU}); overflow: hidden;
  perspective: {F}cqh; perspective-origin: calc(50% + var(--dx) * 1cqh) 0; }}
/* the slicks lie over both noise sheets: where the water is glassy it does not sparkle */
.fn > .p {{ z-index: 1; }}
.fn::before, .fn::after {{ content: ""; position: absolute; inset: 0 -{NZT}cqh 0 0; background: url(textures/nz1.png) 0 0 / {NZT}cqh 100% repeat-x;
  image-rendering: pixelated; will-change: transform; animation: nz {NZT / OPT.get('nzspeed', 1.3):.2f}s linear infinite; }}
.fn::after {{ background-image: url(textures/nz2.png); opacity: .5; animation-duration: {NZT / OPT.get('nzspeed', 1.3) / .87:.2f}s; animation-direction: reverse; }}
@keyframes nz {{ to {{ transform: translate3d(-{NZT}cqh, 0, 0); }} }}
body.raw .sea {{ filter: none; }}
/* the last few pixels of sea melt into the sky, as through a real lens */
.lip {{ position: absolute; left: 50%; top: {HORIZON}vh; width: 440vh; height: .18vh; margin-left: calc(-220vh + var(--dx) * 1vh);
  background: url(textures/skylip.webp) 0 -2vh / 440vh 4vh;
  -webkit-mask-image: linear-gradient(#000a, #0000); mask-image: linear-gradient(#000a, #0000); }}
/* film grain: a tile of black or white pixels over the image each filter adds last (the clear sky, the sea's base colour),
   one texel per pixel of the sky's surface, jumping sideways to another place sixteen times a second (a layer that
   also jumped up and down was left partly undrawn) */
.gn {{ position: absolute; left: 0; width: 100%; top: calc(var(--q) * {3 * int(SEA) // QU}); height: calc(var(--q) * {int(SEA) // QU}); }}
.cn, .gn {{ overflow: hidden; }}
.cn::after, .gn::after {{ content: ""; position: absolute; inset: 0 -256px 0 0; background: url(textures/grain.png) 0 0 / 256px 256px;
  image-rendering: pixelated; will-change: transform; animation: gr .5s steps(8) infinite; }}
@keyframes gr {{ to {{ transform: translate3d(-256px, 0, 0); }} }}
@media (min-resolution: 1.5x) {{
  .cn::after, .gn::after {{ inset: 0 -128px 0 0; background-size: 128px 128px; animation-name: gr2; }}
}}
@keyframes gr2 {{ to {{ transform: translate3d(-128px, 0, 0); }} }}
.p, .f {{ position: absolute; left: calc(50% + var(--dx) * 1cqh); top: 0; transform-origin: 50% 0; }}
.lx, .ly {{ position: absolute; display: block; will-change: transform; }}
/* a plane reaches much further than its waves do (see wave_plane in tools/build.py): the texture is painted on the
   near part only, and the empty rest of the layer costs no memory */
.ly::before {{ content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: var(--h); background: var(--i) 0 100% / var(--b); }}
@media (prefers-reduced-motion: reduce) {{ .lx, .ly, .cx, .cy, .fn::before, .fn::after, .cn::after, .gn::after {{ animation-play-state: paused; }} }}
@keyframes mx {{ to {{ transform: translate3d(var(--t), 0, 0); }} }}
@keyframes my {{ to {{ transform: translate3d(0, var(--t), 0); }} }}
'''
    html = ''
    acc = 0.
    dn = D0 * .97
    skip = OPT.get('skip', [])
    # the slicks: one tile of translucent gray drifting with the wind, over the ripples and over the sparkle noise
    T = SLICK['tile'] * M
    kx = T / TW
    ky = kx * AN
    dfar = SLICK['reach'] * M
    hd = math.radians(SLICK['along'])
    tx, ty = SLICK['tile'] / (SLICK['speed'] * math.sin(hd)), SLICK['tile'] / (SLICK['speed'] * math.cos(hd))
    slick = lambda op: '' if OPT.get('noslick') else wave_plane(WP * dfar / F * 1.03 / kx, dfar, dn, kx, ky,
        f'<i class="lx" style="inset:0 0 0 {L_(-TW)};--t:{L_(TW)};animation:mx {tx:.0f}s linear infinite">'
        f'<i class="ly" style="inset:{L_(-T / ky)} 0 0 0;--t:{L_(T / ky)};animation:my {ty:.0f}s linear infinite;opacity:{op};'
        f'--h:{L_((dfar - dn) / ky + T / ky)};--i:url(textures/slick.png);--b:{L_(TW)} {L_(T / ky)}"></i></i>')
    for B in BANDS:
        ds, de = B['ds'], B['de']
        dfar = min(de, 12000) * M * 1.06
        for L in B['layers']:
            acc += L['sigma']
            if L['name'] in skip or not L['draw']:
                continue
            T = L['tile'] * M
            TWd = TW
            kx = T / TWd
            ky = kx * AN
            th_ = T / ky
            df = max(dfar, kx * F * 1.02)                # origin far enough that the layer is not rastered above 1:1
            ww = WP * dfar / F * 1.03
            w, h = ww / kx, (df - dn) / ky
            c = math.sqrt(G * L['lam'] / (2 * math.pi))
            hd = math.radians(L['heading'])
            vx, vy = c * math.sin(hd), c * math.cos(hd)
            tx, ty = L['tile'] / abs(vx), L['tile'] / abs(vy)
            print(f"{L['name']}: tile {L['tile']:7.2f} m  kx {kx:7.3f}  plane {w:6.1f} x {h:6.1f} vh  to {df / M:7.0f} m  fade {ds:5.0f}-{de:5.0f} m  T {tx:6.1f}/{ty:5.1f} s")
            html += wave_plane(w, dfar, dn, kx, ky,
                          f'<i class="lx" style="inset:0 0 0 {L_(-TWd)};--t:{L_(TWd)};animation:mx {tx:.2f}s linear infinite{" reverse" if vx < 0 else ""}">'
                          f'<i class="ly" style="inset:{L_(-th_)} 0 0 0;--t:{L_(th_)};animation:my {ty:.2f}s linear infinite{" reverse" if vy < 0 else ""};opacity:{L["sigma"] / acc:.4f};'
                          f'--h:{L_((dfar - dn) / ky + th_)};--i:url(textures/{L["name"]}.png);--b:{L_(TWd)} {L_(th_)}"></i></i>', L['dens'] > 1)
        # gray plane on the water that removes this band (and everything finer) with distance
        if not B['fade'] or not B['draw']:
            continue
        dfar = max(max(b_['layers'][0]['tile'] * M / TW * F * 1.02 for b_ in BANDS[:BANDS.index(B) + 1]), dfar) * 1.01
        near = max(dn, ds * M * .96)
        LF = 32.
        kx = WP * dfar / F * 1.05 / LF
        df = kx * F * 1.7                                # far origin: rastered at 32 x 64 cqh, up to --s = 2.5
        ky = (df - near) / (2 * LF)
        p1, p2 = (df - de * M) / (df - near) * 100, (df - ds * M) / (df - near) * 100
        html += (f'<div class="f" style="width:{LF}cqh;height:{2 * LF}cqh;margin-left:{-LF / 2}cqh;background:linear-gradient(#808080 {p1:.4f}%,#80808000 {p2:.4f}%);'
                 f'transform:translate3d(0,{H}cqh,{F - df:.2f}cqh) rotateX(90deg) scale({kx:.5f},{ky:.5f})"></div>\n')
        if B['key'] == 'b':
            html += slick(SLICK['ripple'])
    return css, html, slick(1)


lip_image()
noise_image()
grain_image()
css, html, slick = build()
(ROOT / 'style.css').write_text('/* generated by tools/build.py: edit the generator, not this file */' + css)
(ROOT / 'index.html').write_text(f'''<!doctype html>
<!-- generated by tools/build.py: edit the generator, not this file -->
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#16324a">
<meta name="description" content="只用 HTML 與 CSS 做出的逆光海面，沒有 JavaScript。">
<title>海</title>
<link rel="stylesheet" href="style.css">
</head>
<body>
<main role="img" aria-label="逆光的海面：低角度的太陽在畫面外的左上方，卷雲散在天空，海面上有一道通往海平線的波光">
<div class="stage"><div class="sk"><div class="cb">
{cloud_planes()}</div><div class="cg"></div><div class="ca"></div><div class="cc"></div><div class="cn"></div></div><div class="sea"><div class="buf">
{html}</div><div class="fv"></div><div class="fa"></div><div class="fb"></div><div class="gn"></div><div class="fw"></div><div class="fn">
{slick}</div></div></div>
<div class="lip"></div>
</main>
{filter_svg().replace('</svg>', sky_filter_svg() + chr(10) + '</svg>')}
</body>
</html>
''')
