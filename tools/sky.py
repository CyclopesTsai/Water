#!/usr/bin/env python3
"""Offline sky renderer for the seascape (late-afternoon maritime sky, linear HDR).

    .venv/bin/python tools/sky.py                 # full render  -> build/sky/
    .venv/bin/python tools/sky.py --preview       # fast low-res look (1/4 scale) -> build/sky/preview/
    .venv/bin/python tools/sky.py --scale 0.5     # anything in between
    .venv/bin/python tools/sky.py --only view     # view | refl | clear (clear = no clouds at all)
    .venv/bin/python tools/sky.py --no-cirrus     # leave the high cloud out
    .venv/bin/python tools/sky.py --cumulus       # add distant cumulus (off by default, see below)
    .venv/bin/python tools/sky.py --window=-89,89,0,40 --scale 0.5 --tag crop   # part of the view -> preview/crop.png

Outputs (build/sky/, full run about 3 minutes on 8 cores; deterministic)
-----------------------------------------------------------------------
  view_clear.npy         (1000, 8800, 3)  cloudless sky, pinhole view at 20 px/vh, row 0 = top (y = 48 vh)
  view_clouds_far.npy    (1000, 8800, 4)  straight RGBA: the high cirrus sheet (9.5 km)
  view_clouds_near.npy   (1000, 8800, 4)  straight RGBA: distant cumulus.  Alpha is 0 everywhere unless
                         --cumulus is given: the cumulus still reads as modelling clay next to the cirrus.
                         full sky = near OVER far OVER clear.  Straight colours of the thin cirrus next
                         to the sun are far above 1 (bright but nearly transparent): premultiply before
                         any 8-bit conversion.  Rows with y < 0 are a sideways-blurred bleed margin.
  refl.npy               (672, 2080, 3)  the same sky (clear + cloud) as a reflection environment,
                         x = F tan(azimuth), row = elevation (0..60 degrees), row 0 = horizon
  sun.json               sun direction, direct irradiance at sea level, sky ambient, image geometry (ppv)
  *_preview.png          tone-mapped looks (refl_preview.png is flipped so that up is up)

Model in one paragraph: clear sky = numeric single scattering (Rayleigh + maritime aerosol + ozone) with
a transmittance LUT and an isotropic multiple-scattering LUT (Hillaire 2020), phase functions applied
per pixel.  Cirrus = a thin shell with a 2-D optical-depth field made of (1) a very soft cirrostratus
veil, (2) a few hundred explicit long filaments that grow out of it: each is a bundle with its own heading
(three families 20-odd degrees apart, so some cross), a slowly varying centre line, width and density,
staggered wandering strands and a diffuse halo stored in a per-filament table that is pre-blurred for
level-of-detail, a fractal fibre texture in the filament's own frame and multi-scale lumps; widths run
from 0.25 to 3.5 km; where the view runs along a bundle its fine structure is partly dropped (seen
end-on it reads as a comb, or as speckle near the horizon), (3) beyond ~200 km the older streak-texture field, which only shows as the low
bands above the horizon.  Lighting: slab single scattering with an ice phase function plus one
multiple-scattering octave and sky ambient; aerial perspective from a 3-D LUT.  Cumulus (optional) =
ray-marched world-space volume.

README (radiometric convention)
-------------------------------
* Everything written to .npy is LINEAR scene-referred radiance in linear-sRGB primaries (D65),
  float32, not tone-mapped, not clipped, no sun disc.
* Unit: 1.0 = radiance of a perfect white diffuse surface facing the un-attenuated (top of
  atmosphere) sun, i.e. the TOA solar irradiance is pi * SUN_TOA_RGB.  Blue sky is ~0.05-0.3,
  the aureole just under the sun reaches several units.
* Previews (*.png) use:  display = sRGB_OETF( aces( EXPOSURE * linear ) )  with
  aces(x) = x(2.51x+0.03) / (x(2.43x+0.59)+0.14)   (Narkowicz fit), EXPOSURE below.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, map_coordinates

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'build' / 'sky'
CACHE = OUT / 'cache'

# ----------------------------------------------------------------------------- scene constants
F = 160.0                      # focal length in vh
CAM_H = 0.008                  # camera height above the sea, km
SUN_AZ, SUN_EL = -11.0, 17.0   # degrees; azimuth 0 = optical axis, negative = left
VIEW = dict(x0=-220.0, x1=220.0, y0=-2.0, y1=48.0, ppv=20)     # pinhole, row 0 = top
REFL = dict(x0=-260.0, x1=260.0, y1=168.0, ppv=4)              # x = F tan(az), e = y/F rad, row 0 = horizon
CROP = dict(x0=-89.0, x1=89.0, y0=0.0, y1=40.0)                # what a 16:9 screen shows above the horizon
EXPOSURE = 1.1                 # preview only
SEED = 20261222

# ----------------------------------------------------------------------------- atmosphere constants
RE = 6371.0                    # km
ATM_TOP = 80.0
# TOA solar irradiance / pi, linear sRGB (5800 K sun seen by a D65 camera), luminance 1
# times the white-balance gains of a camera set to 5500 K daylight (D55 -> neutral).
SUN_5800K = np.array([1.07, 0.99, 0.91])
WHITE_BALANCE = np.array([0.906, 1.013, 1.215])
SUN_TOA_RGB = SUN_5800K * WHITE_BALANCE
# Rayleigh: broadband-effective coefficients for the sRGB primaries (between the 680/550/440 nm
# line values and the 610/550/465 nm band centroids), /km at sea level
BETA_R = np.array([6.8e-3, 13.2e-3, 29.5e-3])
H_R = 8.0
# Maritime aerosol: nearly grey (Angstrom ~0.4), strongly forward scattering
MIE_SEA_LEVEL = 0.010          # scattering coefficient at sea level, /km
MIE_TINT = np.array([0.96, 1.0, 1.07])
MIE_SSA = 0.97
H_M = 2.5
# aerosol phase function: sum of Henyey-Greenstein lobes (weight, g)
MIE_LOBES = ((0.40, 0.65), (0.40, 0.88), (0.15, 0.97), (0.05, -0.30))
# ozone absorption (Chappuis), tent profile centred at 25 km
BETA_O = np.array([1.5e-3, 1.6e-3, 0.25e-3])   # broadband-effective for the sRGB primaries
SEA_ALBEDO = np.array([0.04, 0.06, 0.08])

_el, _az = math.radians(SUN_EL), math.radians(SUN_AZ)
SUN = np.array([math.cos(_el) * math.sin(_az), math.cos(_el) * math.cos(_az), math.sin(_el)])


def hg(g, c):
    return (1 - g * g) / (4 * math.pi * (1 + g * g - 2 * g * c) ** 1.5)


def phase_rayleigh(c):
    return 3 / (16 * math.pi) * (1 + c * c)


def phase_mie(c):
    return sum(w * hg(g, c) for w, g in MIE_LOBES)


def atm_density(h):
    """Relative densities of air, aerosol and ozone at altitude h (km)."""
    h = np.maximum(h, 0.0)
    return np.exp(-h / H_R), np.exp(-h / H_M), np.maximum(0.0, 1 - np.abs(h - 25.0) / 15.0)


def atm_coeffs(h):
    """(scattering_R, scattering_M, extinction) RGB at altitude h, arrays (...,3)."""
    r, m, o = atm_density(h)
    sr = r[..., None] * BETA_R
    sm = m[..., None] * (MIE_SEA_LEVEL * MIE_TINT)
    return sr, sm, sr + sm / MIE_SSA + o[..., None] * BETA_O


class Atmosphere:
    """Rayleigh + aerosol + ozone, single scattering integrated numerically, plus the
    isotropic infinite-order multiple-scattering term of Hillaire 2020 (2-D LUT)."""

    NH, NMU = 64, 96

    def __init__(self):
        self._build_transmittance()
        self._build_multiscatter()

    # LUT parametrisation: h = ATM_TOP * u^2, mu in [-0.25, 1]
    def _coords(self, h, mu):
        u = np.sqrt(np.clip(h, 0, ATM_TOP) / ATM_TOP) * (self.NH - 1)
        v = (np.clip(mu, -0.25, 1) + 0.25) / 1.25 * (self.NMU - 1)
        return np.stack([u, v])

    def _build_transmittance(self):
        h = ATM_TOP * (np.arange(self.NH) / (self.NH - 1)) ** 2
        mu = np.arange(self.NMU) / (self.NMU - 1) * 1.25 - 0.25
        H, MU = np.meshgrid(h, mu, indexing='ij')
        r0 = RE + H
        disc = (r0 * MU) ** 2 + (RE + ATM_TOP) ** 2 - r0 ** 2
        tmax = -r0 * MU + np.sqrt(np.maximum(disc, 0))
        hits = (MU < 0) & ((r0 * MU) ** 2 - (r0 ** 2 - RE ** 2) > 0)
        n = 200
        tau = np.zeros(H.shape + (3,))
        for i in range(n):
            # quadratic spacing: dense near the start where density is highest for upward rays
            a, b = (i / n) ** 2, ((i + 1) / n) ** 2
            t = tmax * (a + b) / 2
            hh = np.sqrt(r0 ** 2 + t ** 2 + 2 * r0 * t * MU) - RE
            tau += atm_coeffs(hh)[2] * (tmax * (b - a))[..., None]
        T = np.exp(-tau)
        T[hits] = 0.0
        self.T = T.astype(np.float64)

    def sun_transmittance(self, h, mu):
        c = self._coords(h, mu)
        return np.stack([map_coordinates(self.T[..., k], c, order=1, mode='nearest') for k in range(3)], -1)

    def _build_multiscatter(self):
        nh, nm = 24, 24
        h = ATM_TOP * (np.arange(nh) / (nh - 1)) ** 2
        mus = np.arange(nm) / (nm - 1) * 1.25 - 0.25
        # directions on the sphere
        nth, nph = 12, 16
        ct = (np.arange(nth) + .5) / nth * 2 - 1
        ph = (np.arange(nph) + .5) / nph * 2 * math.pi
        CT, PH = np.meshgrid(ct, ph, indexing='ij')
        st = np.sqrt(1 - CT ** 2)
        dirs = np.stack([st * np.cos(PH), st * np.sin(PH), CT], -1).reshape(-1, 3)
        H, MS, D = np.meshgrid(h, mus, np.arange(len(dirs)), indexing='ij')
        d = dirs[D]
        r0 = RE + np.maximum(H, 1e-3)
        sun = np.stack([np.sqrt(1 - MS ** 2), np.zeros_like(MS), MS], -1)
        mu = d[..., 2]
        disc_g = (r0 * mu) ** 2 - (r0 ** 2 - RE ** 2)
        hit = (mu < 0) & (disc_g > 0)
        t_top = -r0 * mu + np.sqrt((r0 * mu) ** 2 + (RE + ATM_TOP) ** 2 - r0 ** 2)
        t_g = -r0 * mu - np.sqrt(np.maximum(disc_g, 0))
        tmax = np.where(hit, t_g, t_top)
        n = 40
        T = np.ones(H.shape + (3,))
        L2 = np.zeros_like(T)
        fms = np.zeros_like(T)
        dsun = (d * sun).sum(-1)
        for i in range(n):
            a, b = (i / n) ** 2, ((i + 1) / n) ** 2
            t = tmax * (a + b) / 2
            dt = (tmax * (b - a))[..., None]
            r = np.sqrt(r0 ** 2 + t ** 2 + 2 * r0 * t * mu)
            hh = r - RE
            mu_s = (r0 * MS + t * dsun) / r
            sr, sm, ext = atm_coeffs(hh)
            ss = sr + sm
            seg = np.exp(-ext * dt)
            w = T * (1 - seg) / ext
            L2 += w * ss * self.sun_transmittance(hh, mu_s) / (4 * math.pi)
            fms += w * ss
            T *= seg
        # ground bounce (Lambertian sea)
        rg = np.stack([d[..., 0] * tmax, d[..., 1] * tmax, r0 + d[..., 2] * tmax], -1)
        ng = rg / np.linalg.norm(rg, axis=-1, keepdims=True)
        mu_g = np.clip((ng * sun).sum(-1), 0, 1)
        Lg = self.sun_transmittance(np.zeros_like(mu_g), mu_g) * mu_g[..., None] * SEA_ALBEDO / math.pi
        L2 += np.where(hit[..., None], T * Lg, 0)
        psi = L2.mean(2)            # sphere average == integral * isotropic phase
        f = fms.mean(2)
        self.PSI = psi / (1 - f)
        self._ms_shape = (nh, nm)

    def multiscatter(self, h, mu):
        nh, nm = self._ms_shape
        u = np.sqrt(np.clip(h, 0, ATM_TOP) / ATM_TOP) * (nh - 1)
        v = (np.clip(mu, -0.25, 1) + 0.25) / 1.25 * (nm - 1)
        c = np.stack([u, v])
        return np.stack([map_coordinates(self.PSI[..., k], c, order=1, mode='nearest') for k in range(3)], -1)

    def march(self, d, t_edges, h0=CAM_H, sub=1):
        """Integrate from the camera along unit directions d (N,3) through distance bins
        t_edges (N,K+1).  Returns cumulative T, SR, SM, SMS, each (N,K,3), such that
        radiance(0..t_k) = pi*SUN_TOA_RGB * (phase_R*SR + phase_M*SM + SMS)."""
        N, K = len(d), t_edges.shape[1] - 1
        r0 = RE + h0
        mu = d[:, 2]
        dsun = d @ SUN
        T = np.ones((N, 3))
        SR, SM, SS = np.zeros((N, 3)), np.zeros((N, 3)), np.zeros((N, 3))
        out = [np.empty((N, K, 3)) for _ in range(4)]
        for k in range(K):
            a, b = t_edges[:, k], t_edges[:, k + 1]
            dt = ((b - a) / sub)[:, None]
            for j in range(sub):
                t = a + (b - a) * (j + .5) / sub
                r = np.sqrt(r0 ** 2 + t ** 2 + 2 * r0 * t * mu)
                h = r - RE
                mu_s = (r0 * SUN[2] + t * dsun) / r
                sr, sm, ext = atm_coeffs(h)
                seg = np.exp(-ext * dt)
                w = T * (1 - seg) / ext
                ts = self.sun_transmittance(h, mu_s)
                SR += w * sr * ts
                SM += w * sm * ts
                SS += w * (sr + sm) * self.multiscatter(h, mu_s)
                T *= seg
            for o, v in zip(out, (T, SR, SM, SS)):
                o[:, k] = v
        return out

    def sky(self, d, h0=CAM_H, n=56):
        """Clear-sky radiance to space along directions d (N,3). Returns (N,3) factors (SR, SM, SMS)."""
        r0 = RE + h0
        mu = d[:, 2]
        tmax = -r0 * mu + np.sqrt((r0 * mu) ** 2 + (RE + ATM_TOP) ** 2 - r0 ** 2)
        e = (np.arange(n + 1) / n) ** 2.5
        _, SR, SM, SS = self.march(d, tmax[:, None] * e[None, :], h0)
        return SR[:, -1], SM[:, -1], SS[:, -1]


def radiance(d, SR, SM, SS):
    c = np.clip(d @ SUN, -1, 1)[..., None]
    return math.pi * SUN_TOA_RGB * (phase_rayleigh(c) * SR + phase_mie(c) * SM + SS)


# ----------------------------------------------------------------------------- projections
DZ_MIN = -0.0012   # rays are clamped just above the geometric horizon (dip = -0.00158 rad)


def view_dirs(xs, ys):
    """Pinhole directions for image-plane coordinates (vh). Returns (len(ys), len(xs), 3)."""
    X, Y = np.meshgrid(xs, ys)
    d = np.stack([X, np.full_like(X, F), Y], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return clamp_horizon(d)


def refl_dirs(xs, ys):
    X, Y = np.meshgrid(xs, ys)
    az, el = np.arctan(X / F), Y / F
    d = np.stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)], -1)
    return clamp_horizon(d)


def clamp_horizon(d):
    low = d[..., 2] < DZ_MIN
    if low.any():
        h = np.hypot(d[..., 0], d[..., 1])
        s = math.sqrt(1 - DZ_MIN ** 2) / h
        d = np.where(low[..., None], np.stack([d[..., 0] * s, d[..., 1] * s, np.full_like(h, DZ_MIN)], -1), d)
    return d


def grid(proj, kind, scale):
    ppv = proj['ppv'] * scale
    w = int(round((proj['x1'] - proj['x0']) * ppv))
    xs = proj['x0'] + (np.arange(w) + .5) / ppv
    if kind == 'view':
        hgt = int(round((proj['y1'] - proj['y0']) * ppv))
        ys = proj['y1'] - (np.arange(hgt) + .5) / ppv
    else:
        hgt = int(round(proj['y1'] * ppv))
        ys = (np.arange(hgt) + .5) / ppv
    return xs, ys


def clear_sky(atm, kind, xs, ys, stride=12):
    """Clear-sky radiance image.  The integrals are smooth in azimuth, so they are evaluated on
    every row but only every `stride`-th column, interpolated, and the (sharp) phase functions
    are applied per pixel."""
    from scipy.interpolate import CubicSpline
    dirs_fn = view_dirs if kind == 'view' else refl_dirs
    n = max(int(math.ceil(len(xs) / stride)), 8)
    xc = np.linspace(xs[0], xs[-1], n)
    out = np.empty((len(ys), len(xs), 3), np.float32)
    for r in range(0, len(ys), 128):                 # row bands keep the memory use flat
        yb = ys[r:r + 128]
        parts = [p.reshape(len(yb), n, 3) for p in atm.sky(dirs_fn(xc, yb).reshape(-1, 3))]
        full = [CubicSpline(xc, p, axis=1)(xs) for p in parts]
        out[r:r + 128] = radiance(dirs_fn(xs, yb), *full)
    return out


# ----------------------------------------------------------------------------- cloud constants
# Lengths in km.  The cumulus field is a function of world position, so both projections (and
# any other camera) see the same clouds.
FIELD = dict(x0=-224.0, x1=224.0, y0=-4.0, y1=140.0, cell=0.05, seed=SEED + 1,
             k0=1 / 2.5,          # spectrum knee (cycles/km): blobs up to ~1.5 km
             slope=1.9,           # amplitude ~ k^-slope above the knee
             smooth=0.22,         # km; Gaussian roll-off of the small scales (3-D noise takes over)
             wind_dir=35.0, aniso=1.35,   # cloud streets: features stretched along this azimuth
             thr=1.60,            # threshold in sigmas -> areal coverage
             cluster=0.65, cluster_km=30.0,   # mesoscale modulation of the threshold
             rc=0.30, rc_out=0.10,        # km; shape S = 1 - exp(-D / rc) inside, D / rc_out outside (D = signed distance)
             min_halfwidth=0.07,  # km; smaller scraps are dropped (they read as cotton balls)
             min_km=15.0,         # no cumulus nearer than this: they are distant supporting actors
             min_km_side=45.0,    # ... rising to this 60 degrees or more away from the sun's azimuth: front-lit
             side_deg=(25.0, 60.0),   # heaps read as modelling clay, back-lit hazy ones as cloud
             ytop_limit=10.0)     # cull clouds whose top would rise above this image y (vh), ~4 degrees
CLOUD = dict(base=0.62, top=1.7, sigma=45.0,
             z0=0.10,                     # widest level, as a fraction of the cloud depth (flat-bottomed heaps)
             shear=(0.22, 0.10),          # horizontal lean per km of height (x, y)
             wa=0.30, pa=2.4,             # billow noise (600/300/150 m domes): weight, period
             wb=0.040, pb=0.30,           # detail noise (60/30/15 m)
             pw=1.7, wisp_erode=0.25,     # wispiness modulation period, extra erosion
             q=1.4,                       # height profile exponent (2 = dome, 1 = cone)
             base_rough=0.012,            # km of base undulation per unit billow noise
             soft=0.03, soft_light=0.12, kb=6.0,
             g=0.85)
LIGHT_STEPS = np.array([0.02, 0.035, 0.06, 0.10, 0.17, 0.28, 0.45, 0.75])
AO_STEPS = np.array([0.025, 0.06, 0.14])
AO_K = 0.35
STEP = dict(px=1.2, min=0.004, max=0.14, tmax=135.0)   # step = px * pixel footprint
# cloud droplet phase function: (weight, g) lobes
CLOUD_LOBES = ((0.50, 0.92), (0.42, 0.72), (0.08, -0.25))


def phase_cloud(c):
    return sum(w * hg(g, c) for w, g in CLOUD_LOBES)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ----------------------------------------------------------------------------- noise
def worley(n, cells, seed):
    """Tileable 3-D Worley F1 (distance in cell units)."""
    rng = np.random.default_rng(seed)
    pts = rng.random((cells, cells, cells, 3))
    g = ((np.arange(n) + .5) / n * cells).astype(np.float32)
    X, Y, Z = np.meshgrid(g, g, g, indexing='ij')
    cx, cy, cz = (np.floor(a).astype(int) for a in (X, Y, Z))
    best = np.full(X.shape, 9., np.float32)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            for oz in (-1, 0, 1):
                f = pts[(cx + ox) % cells, (cy + oy) % cells, (cz + oz) % cells].astype(np.float32)
                d2 = ((X - cx - ox - f[..., 0]) ** 2 + (Y - cy - oy - f[..., 1]) ** 2
                      + (Z - cz - oz - f[..., 2]) ** 2)
                np.minimum(best, d2, out=best)
    return np.sqrt(best)


def fbm3(n, beta, seed):
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(n, 1 / n)
    fx, fy, fz = np.meshgrid(f, f, np.fft.rfftfreq(n, 1 / n), indexing='ij')
    k = np.sqrt(fx ** 2 + fy ** 2 + fz ** 2)
    k[0, 0, 0] = 1
    a = np.fft.irfftn(np.fft.rfftn(rng.standard_normal((n, n, n))) * k ** (-beta / 2), s=(n, n, n), axes=(0, 1, 2))
    return (a / a.std()).astype(np.float32)


def _norm(a):
    return ((a - a.mean()) / a.std()).astype(np.float32)


def make_tex_a(seed):
    n = 128
    dome = lambda cells, s: 1 - np.minimum(worley(n, cells, s) / 0.9, 1) ** 2
    return _norm(.5 * dome(4, seed) + .3 * dome(8, seed + 1) + .2 * dome(16, seed + 2))


def make_tex_b(seed):
    n = 128
    dome = lambda cells, s: 1 - np.minimum(worley(n, cells, s) / 0.9, 1) ** 2
    a = _norm(.45 * dome(5, seed) + .33 * dome(10, seed + 1) + .22 * dome(20, seed + 2))
    return _norm(a + .35 * fbm3(n, 2.6, seed + 3))


def rotation(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q


def cached(name, params, fn):
    import hashlib
    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(repr(params).encode()).hexdigest()[:10]
    path = CACHE / f'{name}-{key}.npy'
    if not path.exists():
        for old in CACHE.glob(f'{name}-*.npy'):
            old.unlink()
        t = time.time()
        np.save(path, fn())
        print(f'  built {path.name} in {time.time() - t:.1f}s')
    return str(path)


# ----------------------------------------------------------------------------- cloud field (2-D maps)
def make_field():
    """2-D maps of the cumulus field: S (shape value: 0 at the footprint edge, -> 1 deep inside,
    negative outside; full resolution) and half-resolution maps SKIP (km to the nearest possible
    cloud), HGT (cloud depth, km), BOFF (base offset, km), WISP (0 crisp .. 1 ragged)."""
    from scipy.ndimage import label, maximum as lmax, minimum as lmin, mean as lmean, distance_transform_edt, gaussian_filter
    P = FIELD
    cell = P['cell']
    nx, ny = int(round((P['x1'] - P['x0']) / cell)), int(round((P['y1'] - P['y0']) / cell))
    rng = np.random.default_rng(P['seed'])
    fx, fy = np.meshgrid(np.fft.rfftfreq(nx, cell), np.fft.fftfreq(ny, cell))
    th = math.radians(P['wind_dir'])
    u = fx * math.sin(th) + fy * math.cos(th)      # along the wind (azimuth measured from +y)
    v = fx * math.cos(th) - fy * math.sin(th)
    k = np.sqrt((u * P['aniso']) ** 2 + v ** 2)
    del fx, fy, u, v
    white = np.fft.rfft2(rng.standard_normal((ny, nx), dtype=np.float32))
    amp = (k ** 2 + P['k0'] ** 2) ** (-P['slope'] / 2) * np.exp(-(k * P['smooth']) ** 2)
    C = np.fft.irfft2(white * amp, s=(ny, nx)).astype(np.float32)
    C /= C.std()
    white = np.fft.rfft2(rng.standard_normal((ny, nx), dtype=np.float32))
    amp = np.exp(-(k * P['cluster_km'] / 2.2) ** 2) * (k > 0)
    M = np.fft.irfft2(white * amp, s=(ny, nx)).astype(np.float32)
    M /= M.std()
    del white, amp, k
    e = C - (P['thr'] - P['cluster'] * M)
    del C, M
    # footprints -> smooth signed distance (km): constant gradient at every cloud edge
    core = e > 0
    lab, n = label(core)
    small = np.bincount(lab.ravel(), minlength=n + 1) < 4
    small[0] = False
    core &= ~small[lab]
    D = (distance_transform_edt(core) - distance_transform_edt(~core)).astype(np.float32) * cell
    D = gaussian_filter(D, 0.8)
    S = np.where(D > 0, (1 - np.exp(-np.maximum(D, 0) / P['rc'])) * (0.72 + 0.28 * np.tanh(np.maximum(e, 0) / 0.5)),
                 D / P['rc_out']).astype(np.float32)
    del e, core
    margin = 2.6 * CLOUD['wa'] * P['rc_out']           # km outside the footprint where billows can still reach
    foot = D > -margin
    lab, n = label(foot, structure=np.ones((3, 3)))
    idx = np.arange(1, n + 1)
    dmax = lmax(D, lab, idx)
    xs = (P['x0'] + (np.arange(nx) + .5) * cell).astype(np.float32)
    ys = (P['y0'] + (np.arange(ny) + .5) * cell).astype(np.float32)
    ymin = lmin(np.broadcast_to(ys[:, None], (ny, nx)), lab, idx)
    R = np.hypot(xs[None, :], ys[:, None])
    rmin = lmin(R, lab, idx)
    off_sun = np.abs(np.degrees(np.arctan2(lmean(np.broadcast_to(xs[None, :], (ny, nx)), lab, idx),
                                           lmean(np.broadcast_to(ys[:, None], (ny, nx)), lab, idx))) - SUN_AZ)
    r_need = P['min_km'] + (P['min_km_side'] - P['min_km']) * smoothstep(*P['side_deg'], off_sun)
    del R, D
    crng = np.random.default_rng(P['seed'] + 7)
    hgt = np.clip(0.12 + 0.75 * dmax, 0.14, 0.55) * crng.uniform(0.8, 1.2, n)
    wisp = np.maximum(crng.random(n) ** 1.5, 1 - dmax / 0.12)      # small clouds are ragged scraps
    boff = crng.normal(0, 0.015, n)
    ztop = CLOUD['base'] + boff + hgt * 1.2 - CAM_H - rmin ** 2 / (2 * RE)
    reach = abs(CLOUD['shear'][1]) * hgt
    ytop = F * ztop / np.maximum(ymin - reach - 0.1, 1e-3)
    keep = (dmax > P['min_halfwidth']) & (ytop < P['ytop_limit']) & (rmin > r_need)
    kept = np.concatenate([[False], keep])[lab]
    print(f'  field: {n} blobs, {int(keep.sum())} kept; areal cover of kept footprints '
          f'{float((kept & (S > 0)).mean()) * 100:.1f}%')
    S[~kept] = np.minimum(S[~kept], -3.0)
    lab2 = np.where(kept, lab, 0)[:ny // 2 * 2, :nx // 2 * 2].reshape(ny // 2, 2, nx // 2, 2).max((1, 3))
    dist, ind = distance_transform_edt(lab2 == 0, return_indices=True)
    near = lab2[ind[0], ind[1]]
    del ind
    skip = np.maximum(dist * (2 * cell) - 3 * cell, 0).astype(np.float32)
    a0 = lambda a, fill: np.concatenate([[fill], a]).astype(np.float32)[near]
    return dict(S=S, SKIP=skip, HGT=a0(hgt, 0.3), BOFF=a0(boff, 0.0), WISP=a0(wisp, 0.5))


def debug_field(S, path, span=110.0):
    """Top-down picture of the cumulus footprints in front of the camera (camera at bottom centre)."""
    P = FIELD
    cell = P['cell']
    i0, i1 = int((-span - P['x0']) / cell), int((span - P['x0']) / cell)
    j0, j1 = int((0 - P['y0']) / cell), int((span - P['y0']) / cell)
    sub = S[j0:j1:4, i0:i1:4][::-1]
    Image.fromarray((np.clip(sub, 0, 1) ** .5 * 255).astype(np.uint8)).save(path)


FIELD_MAPS = ('S', 'SKIP', 'HGT', 'BOFF', 'WISP')


# ----------------------------------------------------------------------------- cloud volume
class Clouds:
    def __init__(self, info):
        self.info = info
        ld = lambda k: np.load(info['paths'][k], mmap_mode='r')
        self.S, self.SKIP, self.HGT, self.BOFF, self.WISP = (ld(k) for k in FIELD_MAPS)
        self.A, self.B, self.P = (np.load(info['paths'][k]) for k in ('A', 'B', 'P'))
        self.RA, self.RB, self.RC, self.RP = (rotation(SEED + 50 + i) for i in range(4))
        self.e_sun = np.array(info['e_sun'])
        self.amb_up = np.array(info['amb_up'])
        self.amb_dn = np.array(info['amb_dn'])
        self.amb_side = np.array(info['amb_side'])

    def side_light(self, az):
        """Ambient-cube entry for a vertical plane facing azimuth az (N,) -> (N,3)."""
        n = len(self.amb_side)
        u = (az / (2 * math.pi) * n) % n
        i = np.floor(u).astype(int)
        f = (u - i)[:, None]
        return self.amb_side[i % n] * (1 - f) + self.amb_side[(i + 1) % n] * f

    @staticmethod
    def tex(vol, x, y, z, period, rot):
        s = vol.shape[0] / period
        c = np.empty((3, len(x)))
        for i in range(3):
            c[i] = (x * rot[i, 0] + y * rot[i, 1] + z * rot[i, 2]) * s
        return map_coordinates(vol, c, order=1, mode='grid-wrap', output=np.float32)

    def smap(self, x, y):
        cell = FIELD['cell']
        return map_coordinates(self.S, np.stack([(y - FIELD['y0']) / cell - .5, (x - FIELD['x0']) / cell - .5]),
                               order=1, mode='nearest', output=np.float32)

    def cell2(self, x, y):
        c2 = FIELD['cell'] * 2
        iy = np.clip(((y - FIELD['y0']) / c2).astype(np.intp), 0, self.SKIP.shape[0] - 1)
        ix = np.clip(((x - FIELD['x0']) / c2).astype(np.intp), 0, self.SKIP.shape[1] - 1)
        return iy, ix

    def body(self, x, y, zr, hgt, S=None):
        """Low-frequency implicit shape b(p) (>0 inside): 2-D shape value, a height profile that
        is widest a little above the base, 3-D billows, flat-ish base.  Used as-is for lighting;
        the view adds finer detail on top."""
        C = CLOUD
        if S is None:
            S = self.smap(x + C['shear'][0] * zr, y + C['shear'][1] * zr)
        a = self.tex(self.A, x, y, zr, C['pa'], self.RA)
        z0 = C['z0'] * hgt
        b = S + C['wa'] * a * (0.15 + 0.85 * np.clip(zr / 0.12, 0, 1)) - np.abs((zr - z0) / (hgt - z0)) ** C['q']
        return np.minimum(b, (zr + 0.008 + C['base_rough'] * a) * C['kb'])

    @staticmethod
    def profile(zr):
        """Liquid water rises (roughly adiabatically) above the base."""
        return 0.4 + 0.6 * np.clip(zr / 0.3, 0, 1)


def march_chunk(job):
    """Ray-march a set of rays through the cumulus slab.  Returns premultiplied radiance (N,3),
    alpha (N,) and alpha-weighted distance (N,)."""
    d, seed, footprint_per_km = job
    cl = _WORKER['clouds']
    C = CLOUD
    N = len(d)
    rng = np.random.default_rng(seed)
    dz = d[:, 2]
    cq = (1 - dz * dz) / (2 * RE)
    t_at = lambda h: (-dz + np.sqrt(dz * dz + 4 * cq * (h - CAM_H))) / (2 * cq)
    t = np.maximum(t_at(C['base'] - 0.1), FIELD['min_km'] - 2.0)
    t_end = np.minimum(t_at(C['top']), STEP['tmax'])
    step_of = lambda tt: np.clip(tt * (footprint_per_km * STEP['px']), STEP['min'], STEP['max'])
    t = t + rng.random(N) * step_of(t)
    cos = d @ SUN
    ph1 = phase_cloud(cos)
    ph2 = 0.8 * hg(0.55, cos) + 0.2 * hg(-0.1, cos)
    dh = np.hypot(d[:, 0], d[:, 1])
    dhx, dhy = d[:, 0] / dh, d[:, 1] / dh
    az_cam = np.arctan2(-dhx, -dhy)                 # azimuth of the direction cloud -> camera
    a_cam, a_back = cl.side_light(az_cam), cl.side_light(az_cam + math.pi)
    a_lat = cl.side_light(az_cam + math.pi / 2) + cl.side_light(az_cam - math.pi / 2)
    Tr = np.ones(N)
    Col = np.zeros((N, 3))
    Dist = np.zeros(N)
    act = np.flatnonzero(t < t_end)
    shx, shy = C['shear']
    sig = C['sigma']
    g1 = 1 - C['g']
    bmax = 1 + 2.6 * C['wa']
    while act.size:
        ta = t[act]
        x, y = d[act, 0] * ta, d[act, 1] * ta
        zr = CAM_H + dz[act] * ta + cq[act] * ta * ta - C['base']
        iy, ix = cl.cell2(x + shx * zr, y + shy * zr)
        skip = cl.SKIP[iy, ix]
        ds = step_of(ta)
        adv = ds.copy()
        far = skip > 0
        if far.any():
            adv[far] = np.maximum(ds[far], skip[far] / 1.3) + rng.random(int(far.sum())) * ds[far]
        m = np.flatnonzero(~far)
        if m.size:
            hgt = cl.HGT[iy[m], ix[m]]
            zm = zr[m] - cl.BOFF[iy[m], ix[m]]
            z0 = C['z0'] * hgt
            k = (bmax - np.abs((zm - z0) / (hgt - z0)) ** C['q'] > 0) & (zm > -0.08)
            m, hgt, zm = m[k], hgt[k], zm[k]
        if m.size:
            xm, ym = x[m], y[m]
            S = cl.smap(xm + shx * zm, ym + shy * zm)
            k = S > -2.6 * C['wa']
            m, S, hgt, zm, xm, ym = (a[k] for a in (m, S, hgt, zm, xm, ym))
        if m.size:
            b = cl.body(xm, ym, zm, hgt, S)
            fp = ta[m] * footprint_per_km                      # pixel footprint, km
            fb = 1 - smoothstep(0.02, 0.045, fp)
            k = b + 2.5 * C['wb'] * fb > 0
            m, S, hgt, zm, xm, ym, b, fb = (a[k] for a in (m, S, hgt, zm, xm, ym, b, fb))
        if m.size:
            wisp = np.clip(cl.WISP[iy[m], ix[m]] * 0.8 + 0.3 * cl.tex(cl.P, xm, ym, zm, C['pw'], cl.RP), 0, 1)
            nb = cl.tex(cl.B, xm, ym, zm, C['pb'], cl.RB)
            b2 = b + C['wb'] * fb * nb * (1 + 1.5 * wisp) - C['wisp_erode'] * wisp
            rho = np.clip(b2 / (C['soft'] * (1 + 3 * wisp)), 0, 1) * cl.profile(zm)
            k = rho > 2e-3
            m, S, hgt, zm, xm, ym, rho = (a[k] for a in (m, S, hgt, zm, xm, ym, rho))
        if m.size:
            j = act[m]
            M = len(m)

            def depth(ux, uy, uz, steps):
                """Optical depth along a direction through the low-frequency shape; each sample
                sits at a random place inside its step so that no contour lines appear."""
                o, s0 = np.zeros(M), 0.0
                for s in steps:
                    sm = s0 + s * rng.random(M)
                    zl = zm + uz * sm
                    bl = cl.body(xm + ux * sm, ym + uy * sm, zl, hgt)
                    o += np.clip(bl / C['soft_light'] + 0.3, 0, 1) * cl.profile(zl) * (sig * s)
                    s0 += s
                return o
            tau = depth(SUN[0], SUN[1], SUN[2], LIGHT_STEPS)
            # --- ambient cube with occlusion: short marches upward and toward the camera side,
            #     the sun march doubles as the occlusion of the far side, a column estimate below
            v_up = 1 / (1 + AO_K * depth(0.0, 0.0, 1.0, AO_STEPS))
            v_cam = 1 / (1 + AO_K * depth(-dhx[j], -dhy[j], 0.25, AO_STEPS))
            v_back = 1 / (1 + AO_K * tau)
            v_dn = 1 / (1 + AO_K * sig * 0.7 * np.clip(zm, 0, None) * np.clip(S / 0.1, 0, 1))
            v_lat = 0.5 * (v_cam + v_back)
            amb = (cl.amb_up * v_up[:, None] + cl.amb_dn * v_dn[:, None] + a_cam[j] * v_cam[:, None]
                   + a_back[j] * v_back[:, None] + a_lat[j] * v_lat[:, None]) / 6
            # --- sun: single scattering + forward multiple scattering + diffusion
            thick = 1 - np.exp(-0.6 * (tau + 1 / v_up - 1))
            sun = ph1[j] * np.exp(-tau) + thick * (0.5 * ph2[j] * np.exp(-0.3 * tau)
                                                    + (0.5 / (g1 * tau + 4 / 3)) / math.pi)
            L = cl.e_sun * sun[:, None] + amb
            a = 1 - np.exp(-rho * sig * ds[m])
            wgt = Tr[j] * a
            Col[j] += L * wgt[:, None]
            Dist[j] += ta[m] * wgt
            Tr[j] *= 1 - a
        t[act] = ta + adv
        act = act[(t[act] < t_end[act]) & (Tr[act] > 0.004)]
    return Col.astype(np.float32), (1 - Tr).astype(np.float32), Dist.astype(np.float32)


_WORKER = {}


def _init_worker(info):
    _WORKER['clouds'] = Clouds(info)


# ----------------------------------------------------------------------------- aerial perspective
class Aerial:
    """Transmittance and in-scattered light between the camera and a point at distance t in
    direction d: 3-D LUT over (azimuth, elevation, log distance)."""
    NA, NE, NT = 33, 44, 48
    AZ = math.radians(63.0)
    DZ1 = 0.90
    T0, T1 = 0.25, 450.0

    def __init__(self, atm):
        az = (np.arange(self.NA) / (self.NA - 1) * 2 - 1) * self.AZ
        dzs = DZ_MIN + (self.DZ1 - DZ_MIN) * (np.arange(self.NE) / (self.NE - 1)) ** 2.2
        A, Z = np.meshgrid(az, dzs, indexing='ij')
        h = np.sqrt(1 - Z ** 2)
        d = np.stack([h * np.sin(A), h * np.cos(A), Z], -1).reshape(-1, 3)
        ts = np.concatenate([[0.0], self.T0 * (self.T1 / self.T0) ** (np.arange(self.NT) / (self.NT - 1))])
        parts = atm.march(d, np.broadcast_to(ts, (len(d), len(ts))), sub=2)
        self.lut = [p.reshape(self.NA, self.NE, self.NT, 3) for p in parts]

    def lookup(self, d, t):
        """d (N,3), t (N,) -> transmittance (N,3), in-scattered radiance (N,3)."""
        az = np.arctan2(d[:, 0], d[:, 1])
        u = (np.clip(az / self.AZ, -1, 1) + 1) / 2 * (self.NA - 1)
        v = np.clip((d[:, 2] - DZ_MIN) / (self.DZ1 - DZ_MIN), 0, 1) ** (1 / 2.2) * (self.NE - 1)
        w = np.log(np.clip(t, self.T0, self.T1) / self.T0) / math.log(self.T1 / self.T0) * (self.NT - 1)
        c = np.stack([u, v, w])
        T, SR, SM, SS = (np.stack([map_coordinates(L[..., k], c, order=1, mode='nearest') for k in range(3)], -1)
                         for L in self.lut)
        return T, radiance(d, SR, SM, SS)


def ambient_light(atm, h=1.0):
    """Sunlight and ambient light at cloud level.  The ambient light is an "ambient cube":
    cosine-weighted mean radiance (irradiance / pi) arriving on planes facing up, down and each
    horizontal azimuth (table over NAZ azimuths, measured like the camera azimuth)."""
    nel, naz = 24, 48
    el = (np.arange(nel) + .5) / nel * (math.pi / 2)
    az = (np.arange(naz) + .5) / naz * 2 * math.pi
    E, A = np.meshgrid(el, az, indexing='ij')
    dom = (np.cos(E) * (math.pi / 2 / nel) * (2 * math.pi / naz)).reshape(-1)     # solid angle per sample
    d = np.stack([np.cos(E) * np.sin(A), np.cos(E) * np.cos(A), np.sin(E)], -1).reshape(-1, 3)
    up = radiance(d, *atm.sky(d, h0=h))
    # ground-level sky irradiance and sea radiance
    g = radiance(d, *atm.sky(d, h0=CAM_H))
    e_sky = (g * (dom * d[:, 2])[:, None]).sum(0)
    e_sun0 = math.pi * SUN_TOA_RGB * atm.sun_transmittance(np.array([CAM_H]), np.array([SUN[2]]))[0]
    sea = SEA_ALBEDO / math.pi * (e_sun0 * SUN[2] + e_sky)
    # looking down from cloud level: haze in-scatter + attenuated sea
    dd = d * np.array([1, 1, -1])
    r0 = RE + h
    mu = dd[:, 2]
    disc = (r0 * mu) ** 2 - (r0 ** 2 - RE ** 2)
    tg = np.where(disc > 0, -r0 * mu - np.sqrt(np.maximum(disc, 0)), 400.0)
    e = np.linspace(0, 1, 25)
    T, SR, SM, SS = atm.march(dd, tg[:, None] * e[None, :], h0=h)
    dn = radiance(dd, SR[:, -1], SM[:, -1], SS[:, -1]) + T[:, -1] * sea
    dirs, rad, w = np.concatenate([d, dd]), np.concatenate([up, dn]), np.concatenate([dom, dom])
    cube = lambda n: (rad * (w * np.maximum(dirs @ n, 0))[:, None]).sum(0) / math.pi
    side_az = np.arange(36) / 36 * 2 * math.pi
    side = np.stack([cube(np.array([math.sin(a), math.cos(a), 0.0])) for a in side_az])
    e_sun = math.pi * SUN_TOA_RGB * atm.sun_transmittance(np.array([h]), np.array([SUN[2]]))[0]
    return dict(e_sun=e_sun, amb_up=cube(np.array([0, 0, 1.0])), amb_dn=cube(np.array([0, 0, -1.0])), amb_side=side,
                e_sun_sea=e_sun0, e_sky_sea=e_sky, sky_mean_sea=(g * dom[:, None]).sum(0) / dom.sum())


# ----------------------------------------------------------------------------- high thin cloud
# Cirrus / cirrostratus: an optically thin sheet on a spherical shell, described by a 2-D field
# of vertical optical depth in world coordinates (km) and lit by single scattering with a
# strongly forward-peaked ice phase function.
CIRRUS = dict(
    alt=9.5, seed=SEED + 300,     # km
    wind_az=48.0,                 # azimuth the fall-streaks trail toward (deg, 0 = optical axis)
    tau=0.60,                     # vertical optical depth of a dense fibre
    # Bending of the streaks: wavelength, amplitude (km).  Kept gentle: where the camera looks along the
    # wind, foreshortening magnifies any sideways wobble about five times and it reads as marbled fluid.
    warp1=(240.0, 4.0),
    warp2=(40.0, 0.35),
    env_km=(170.0, 70.0),         # large patches: wavelength along / across the wind
    env_lo=-1.1, env_hi=0.9,      # envelope noise -> coverage ramp (in sigmas)
    clump_km=(46.0, 17.0),        # clumps inside the patches
    clump_lo=-0.5, clump_hi=0.7, clump_floor=0.22,
    erode=0.35,                   # at the edge of a patch only the densest fibres survive (clean blue gaps)
    streak2=0.41, streak2_w=0.55, # second, finer copy of the streak texture: scale factor, weight
    veil=0.02,                    # smooth cirrostratus veil inside the patches
    fibre=((46.0, 3.4, 0.30), (13.0, 1.3, 0.30)),    # silky modulation: tile along km, across km, strength
    soft=0.06,                    # softness of the erosion threshold
    fibre_var_km=55.0,            # ... which comes and goes on this scale
    origin=(437.0, -89.0))        # shifts the pattern (km): composition control
FILAMENT = dict(
    seed=5,                           # picks the composition (which filaments cross the frame)
    count=460,                        # filaments over the whole visible part of the shell
    region=(-420.0, 420.0, -80.0, 400.0),     # km (x0, x1, y0, y1): where generating heads may sit
    families=((0.0, 0.70), (23.0, 0.18), (-19.0, 0.12)),   # heading relative to wind_az (deg), share
    family_patch_km=120.0,            # the two minor families only occur in patches of this size
    heading_jitter=2.0,               # degrees, per filament
    length_km=(40.0, 240.0),          # log-uniform
    width_km=(0.25, 3.5),             # half-width of the bundle at the head: wisps .. broad soft bands
    narrow_bias=1.7,                  # > 1: more narrow and medium bundles than broad bands
    tau=0.25,                         # peak vertical optical depth of a narrow filament (broad ones are fainter)
    wide_fade=0.6,                    # how much fainter the broadest are
    hook=(0.6, 5.0),                  # share of filaments with a hooked head; hook size in widths
    tuft=(0.4, 1.2),                  # share with a tuft at the head; extra density there
    meander=(0.018, 0.010),           # sideways wander as a fraction of its wavelength: 60-200 km and 15-40 km
    strands=(3, 34),                  # strands in a bundle (narrow .. broad)
    halo=(0.12, 0.45),                # diffuse ice around the strands, relative density (narrow .. broad)
    silk=0.32,                        # strength of the fine striation that runs the length of a bundle
    silk_wide=0.6,                    # ... and how much weaker it is in the broadest bundles (else: a comb)
    along_soft=0.78,                  # share of the fine structure dropped where the view runs along a bundle
    # brushed-cotton texture in each filament's own frame: fractal, so no single streak length stands out
    fibre=((120.0, 4.5, 0.36), (40.0, 1.5, 0.26), (13.0, 0.6, 0.13)),   # tile along km, across km, strength
    lumps=((14.0, 0.42), (4.5, 0.28), (1.5, 0.24), (0.55, 0.14)),   # thick and thin places: scale km, strength
    ragged=((10.0, 0.17), (3.0, 0.08)),     # strands wander inside a bundle: wavelength and amplitude in half-widths
    warp=((150.0, 3.0), (38.0, 0.45)), # the whole field bends together: wavelength, amplitude (km)
    veil=0.024,                       # cirrostratus veil the filaments grow out of: vertical optical depth
    veil_lo=-0.6, veil_hi=1.3,        # envelope noise -> veil ramp (very soft edges)
    far_km=(170.0, 235.0),            # beyond this the older streak-texture field takes over (it only shows
    far_keep=0.5)                     # as low bands near the horizon); share of the filaments kept out there
# per-filament density table over (blur level, position along, position across in half-widths)
QMAX, NQ, NS, SIG0, NLEV = 11.0, 352, 64, 0.08, 7


def _wiggle(rng, t, k):
    """Smooth 1-D noise with about k undulations over t in [0, 1], roughly unit variance."""
    out = 0.0
    for _ in range(3):
        out = out + np.sin(2 * math.pi * (k * rng.uniform(0.45, 1.6) * t + rng.random())) * rng.uniform(0.5, 1.0)
    return out / 1.3


def make_filaments(cov_fn, patch_fn):
    """Explicit cirrus filaments (parameters only; see filament_tables for their internal structure).
    Each one is a bundle along its own heading whose centre line c(s), half-width w(s) and density A(s)
    vary slowly along the length s."""
    P = FILAMENT
    rng = np.random.default_rng(P['seed'])
    x0r, x1r, y0r, y1r = P['region']
    fam_off = [f[0] for f in P['families']]
    fam_p = np.array([f[1] for f in P['families']])
    fam_p /= fam_p.sum()
    ns = 128
    lw0, lw1 = math.log(P['width_km'][0]), math.log(P['width_km'][1])
    fils = []
    for _ in range(200000):
        if len(fils) >= P['count']:
            break
        hx, hy = rng.uniform(x0r, x1r), rng.uniform(y0r, y1r)
        fam = int(rng.choice(len(fam_off), p=fam_p))
        pars = rng.random(24)                       # drawn up front so that rejection never shifts the stream
        sub = np.random.default_rng([P['seed'], len(fils) + 1])
        e = float(cov_fn(np.array([hx]), np.array([hy]))[0])
        if fam > 0:
            e *= float(patch_fn(np.array([hx]), np.array([hy]), fam)[0])
        if pars[0] > 0.04 + 0.96 * e:
            continue
        rel = 0.12 + 0.88 * pars[1] ** P['narrow_bias']     # 0 narrow wisp .. 1 broad band
        w0 = math.exp(lw0 + (lw1 - lw0) * rel)
        L = math.exp(math.log(P['length_km'][0]) + math.log(P['length_km'][1] / P['length_km'][0]) * pars[2])
        L = min(L * (0.45 + 0.95 * rel), 300.0)    # narrow wisps are short, broad bands run on
        th = math.radians(CIRRUS['wind_az'] + fam_off[fam] + P['heading_jitter'] * (2 * pars[3] - 1) * 1.7)
        A0 = P['tau'] * (0.4 + 0.6 * e) * math.exp(0.8 * (pars[4] - 0.5)) * (1 - P['wide_fade'] * rel) * \
            min(1.0, 0.55 + 1.5 * rel)             # the very narrowest are faint too: a bright hairline reads as a contrail
        t = np.linspace(0.0, 1.0, ns)
        sgrid = t * L
        tuft = P['tuft'][1] * pars[6] if pars[5] < P['tuft'][0] else 0.0
        s_t = (3.0 + 5.0 * pars[7]) * w0 + 0.3
        A = A0 * np.exp(0.5 * _wiggle(sub, t, L / (22.0 + 40.0 * pars[9]))) * (1 + tuft * np.exp(-sgrid / s_t))
        w = w0 * (0.5 + 1.0 * t ** 0.8) * np.exp(0.3 * _wiggle(sub, t, L / (25.0 + 40.0 * pars[10])))
        hook = 0.0
        if pars[11] < P['hook'][0]:
            hook = min(P['hook'][1] * (0.3 + 0.7 * pars[12]) * w0, 5.0) * (1 if pars[13] < 0.5 else -1)
        lam, lam2 = 60.0 + 140.0 * pars[15], 15.0 + 25.0 * pars[18]
        c = hook * np.exp(-sgrid / (4.0 + 11.0 * pars[14])) + \
            P['meander'][0] * lam * pars[16] * np.sin(2 * math.pi * (sgrid / lam + pars[17])) + \
            P['meander'][1] * lam2 * pars[19] * np.sin(2 * math.pi * (sgrid / lam2 + pars[20]))
        sn, cs = math.sin(th), math.cos(th)
        px, py = hx + sgrid * sn + c * cs, hy + sgrid * cs - c * sn
        pad = 3.5 * float(w.max()) + 2.5 + sum(a for _, a in P['warp']) * 2.5
        fils.append(dict(hx=hx, hy=hy, sin=sn, cos=cs, L=L, s=sgrid, c=c, w=w, A=A, rel=rel,
                         box=(px.min() - pad, px.max() + pad, py.min() - pad, py.max() + pad), w0=w0, fam=fam))
    return fils


def filament_tables(fils):
    """Internal structure of every filament: density over (s, q) built from strands that start and end
    at different places along the bundle, wander a little, and sit in a diffuse halo.  Stored pre-blurred
    across q at NLEV widths, so that a strand far thinner than a pixel is averaged analytically instead
    of aliasing.  Shape (filaments, NLEV, NS, NQ)."""
    P = FILAMENT
    from scipy.ndimage import gaussian_filter
    qs = np.linspace(-QMAX, QMAX, NQ)
    dq = qs[1] - qs[0]
    t = np.linspace(0.0, 1.0, NS)[:, None]
    out = np.zeros((len(fils), NLEV, NS, NQ), np.float32)
    for i, f in enumerate(fils):
        rng = np.random.default_rng([P['seed'], 7919, i])
        rel = f['rel']
        K = int(round(P['strands'][0] + (P['strands'][1] - P['strands'][0]) * rel ** 0.8 * rng.uniform(0.5, 1.0)))
        halo = P['halo'][0] + (P['halo'][1] - P['halo'][0]) * rel
        T = np.zeros((NS, NQ))
        for k in range(K):
            qk = float(np.clip(rng.normal(0, 0.9), -2.3, 2.3))
            sig = rng.uniform(0.12, 0.40) * (1 + 1.2 * rel * rng.random())
            s0 = 0.38 * rng.random() ** 2
            s1 = rng.uniform(max(0.45, s0 + 0.25), 1.0)
            centre = qk * (0.75 + 0.5 * t) + 0.22 * _wiggle(rng, t, rng.uniform(0.8, 3.0))
            amp = rng.uniform(0.35, 1.0) * np.exp(0.4 * _wiggle(rng, t, rng.uniform(1.0, 4.0)))
            rise = np.clip((t - s0) / rng.uniform(0.05, 0.22), 0, 1)
            fall = np.clip((s1 - t) / (rng.uniform(0.25, 0.7) * (s1 - s0)), 0, 1)
            amp = amp * rise * rise * (3 - 2 * rise) * fall * fall * (3 - 2 * fall)
            T += amp * np.exp(-0.5 * ((qs[None, :] - centre) / sig) ** 2)
        T /= np.percentile(T.max(1), 80)
        T = T / (1 + 0.5 * T)                       # overlapping strands saturate softly
        silk = 0.0                                  # striation: fine across the bundle, persistent along it
        for sq_, wgt in ((0.06, 0.8), (0.14, 1.0), (0.35, 1.0)):
            n = gaussian_filter(rng.standard_normal((NS, NQ)), (NS / rng.uniform(5.0, 11.0), sq_ / dq), mode='nearest')
            silk = silk + wgt * n / n.std()
        T *= np.exp(P['silk'] * (1 - P['silk_wide'] * rel) * rng.uniform(0.5, 1.15) * silk / 1.6)
        ends = np.clip(t / 0.06, 0, 1) * np.clip((1 - t) / 0.3, 0, 1) ** 1.3
        T += halo * np.exp(-0.5 * (qs[None, :] / 1.25) ** 2) * ends
        out[i, 0] = T
        for lev in range(1, NLEV):
            out[i, lev] = gaussian_filter1d(T, SIG0 * 2 ** (lev - 1) / dq, axis=1, mode='constant')
    return out


ICE_LOBES = ((0.20, 0.975), (0.46, 0.87), (0.26, 0.55), (0.08, -0.15))
ICE_MS = (0.45, 0.45)             # multiple-scattering octave: extinction scale, weight


def phase_ice(c):
    return sum(w * hg(g, c) for w, g in ICE_LOBES)


def fbm2(n, beta, seed, lo=1.0, hi=None):
    """Tileable 2-D fractal noise, unit variance; power ~ k^-beta above wavenumber lo,
    rolled off (Gaussian) above wavenumber hi so that lookups do not alias."""
    rng = np.random.default_rng(seed)
    fx, fy = np.meshgrid(np.fft.rfftfreq(n, 1 / n), np.fft.fftfreq(n, 1 / n))
    k = np.hypot(fx, fy)
    amp = (k ** 2 + lo ** 2) ** (-beta / 4)
    if hi:
        amp = amp * np.exp(-(k / hi) ** 2)
    amp[0, 0] = 0
    a = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((n, n), dtype=np.float32)) * amp, s=(n, n))
    return (a / a.std()).astype(np.float32)


def smooth2(n, kc, seed):
    """Tileable band-limited 2-D noise (Gaussian spectrum, ~kc blobs across the tile), unit variance."""
    rng = np.random.default_rng(seed)
    fx, fy = np.meshgrid(np.fft.rfftfreq(n, 1 / n), np.fft.fftfreq(n, 1 / n))
    amp = np.exp(-(fx ** 2 + fy ** 2) / kc ** 2)
    amp[0, 0] = 0
    a = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((n, n))) * amp, s=(n, n))
    return (a / a.std()).astype(np.float32)


STREAK = dict(
    n=4096, period=(260.0, 130.0),    # tile: texels, km along / across the wind
    classes=20,                       # families of fall-streaks, each with its own heading, length and hook
    heading_deg=3.0,                  # spread of the headings between families (sigma)
    length_km=(5.0, 38.0),            # e-folding length of the trails (log-uniform)
    hook_km=0.5,                      # sideways hook next to the generating head (sigma)
    width_km=(0.035, 0.09),           # fibre half-width at the head; grows down the trail
    spread=0.012,                     # widening of a fibre per km of trail
    clusters=13,                      # generating regions per family (mean)
    fibres=(16, 180),                 # fibres per generating region
    head=(0.0, 0.16),                 # share of a fibre's ice that sits in its generating head (uniform range)
    patch_blobs=4.5, patch_thr=0.15)  # each family lives in its own patches of the tile


def make_streak_tex(seed, P=None):
    """Fall-streak texture (cirrus fibratus / uncinus), tileable, 99.5th percentile = 1.
    Built from explicit elements: clusters of generating heads, each head trailing one fibre
    along +u that hooks sideways, widens and thins out.  Families differ in heading, length and
    hook and each occupies its own patches, so the result is bundles of fibres with blue gaps
    in between rather than an even comb."""
    from scipy.ndimage import gaussian_filter
    P = P or STREAK
    n = P['n']
    du, dv = P['period'][0] / n, P['period'][1] / n
    rng = np.random.default_rng(seed)
    acc = np.zeros((n, n // 2 + 1), np.complex64)
    for c in range(P['classes']):
        heading = math.radians(float(np.clip(rng.normal(0, P['heading_deg']), -2.2 * P['heading_deg'], 2.2 * P['heading_deg'])))
        length = math.exp(rng.uniform(math.log(P['length_km'][0]), math.log(P['length_km'][1])))
        hook = rng.normal(0, P['hook_km']) * math.sqrt(length / 15.0)
        s_hook = rng.uniform(2.0, 6.0)
        w0 = rng.uniform(*P['width_km'])
        spread = P['spread'] * rng.uniform(0.5, 1.6)
        head = rng.uniform(*P['head'])
        head_w = rng.uniform(0.07, 0.18)             # km, half-width of the tuft
        # ---- kernel: one fibre, head at the origin
        smax = 4.0 * length
        s = np.arange(0.0, smax, 0.4 * du)
        ku = s * math.cos(heading)
        kv = s * math.sin(heading) + hook * (1 - np.exp(-s / s_hook))
        w = w0 + spread * s
        m = np.exp(-s / length) * (0.4 * du / length) * (1 - head)
        wm = max(w.max(), 0.35)
        pad_u, pad_v = int(3 * wm * 4.0 / du) + 4, int(3 * wm / dv) + 4
        hu = int(ku.max() / du) + 2 * pad_u + 2
        v_lo = kv.min()
        hv = int((kv.max() - v_lo) / dv) + 2 * pad_v + 2
        levels = w0 * (w.max() / w0) ** (np.arange(6) / 5.0)
        ker = np.zeros((hv, hu), np.float32)
        fl = np.clip(np.log(w / w0) / math.log(levels[1] / levels[0]), 0, 4.999)
        iu, iv = ku / du + pad_u, (kv - v_lo) / dv + pad_v
        for k, wl in enumerate(levels):
            wk = np.clip(1 - np.abs(fl - k), 0, 1) * m
            if not wk.any():
                continue
            img = np.zeros((hv, hu), np.float32)
            i0, j0 = np.floor(iu).astype(int), np.floor(iv).astype(int)
            fu, fv = iu - i0, iv - j0
            for dj, di, ww in ((0, 0, (1 - fu) * (1 - fv)), (0, 1, fu * (1 - fv)), (1, 0, (1 - fu) * fv), (1, 1, fu * fv)):
                np.add.at(img, (j0 + dj, i0 + di), wk * ww)
            ker += gaussian_filter(img, (wl / dv, max(1.6 * wl / du, 0.6)), mode='constant')
        img = np.zeros((hv, hu), np.float32)         # the tuft the fibre falls out of
        img[int(round(iv[0])), int(round(iu[0] + 2.0 * head_w / du))] = head
        ker += gaussian_filter(img, (head_w / dv, 4.0 * head_w / du), mode='constant')
        # ---- sources: clusters of heads inside this family's patches
        patch = smooth2(256, P['patch_blobs'], seed + 100 + c)
        src = np.zeros((n, n), np.float32)
        ncl = rng.poisson(P['clusters'])
        placed = 0
        while placed < ncl:
            cu, cv = rng.random(2)
            if patch[int(cv * 256), int(cu * 256)] < P['patch_thr']:
                continue
            placed += 1
            nf = int(math.exp(rng.uniform(math.log(P['fibres'][0]), math.log(P['fibres'][1]))))
            su, sv = rng.uniform(1.5, 7.0), rng.uniform(0.4, 1.3) * math.sqrt(nf / 10.0)
            amp = math.exp(rng.normal(0, 0.45)) * np.exp(rng.normal(0, 0.7, nf))
            fu = (cu * n + rng.normal(0, su, nf) / du) % n
            fv = (cv * n + rng.normal(0, sv, nf) / dv) % n
            i0, j0 = np.floor(fu).astype(int), np.floor(fv).astype(int)
            a, b = fu - i0, fv - j0
            for dj, di, ww in ((0, 0, (1 - a) * (1 - b)), (0, 1, a * (1 - b)), (1, 0, (1 - a) * b), (1, 1, a * b)):
                np.add.at(src, ((j0 + dj) % n, (i0 + di) % n), amp * ww)
        full = np.zeros((n, n), np.float32)
        jj = (np.arange(hv) - pad_v + int(round(v_lo / dv))) % n
        ii = (np.arange(hu) - pad_u) % n
        if hu > n or hv > n:
            raise ValueError('streak kernel larger than the tile')
        full[np.ix_(jj, ii)] = ker
        acc += np.fft.rfft2(src) * np.fft.rfft2(full)
    out = np.fft.irfft2(acc, s=(n, n)).astype(np.float32)
    np.maximum(out, 0, out=out)
    return out / np.percentile(out, 99.5)


class Cirrus:
    def __init__(self, atm):
        P = CIRRUS
        self.N = np.load(cached('cirN', ('n', P['seed'], 2), lambda: smooth2(512, 8.0, P['seed'])))
        self.R = np.load(cached('cirR', ('r', P['seed'], 2), lambda: fbm2(2048, 2.3, P['seed'] + 1, lo=3.0, hi=150.0)))
        self.S = np.load(cached('cirS', ('s', P['seed'], repr(STREAK), 5), lambda: make_streak_tex(P['seed'] + 2)))
        amb = ambient_light(atm, h=P['alt'])
        self.e_sun = amb['e_sun']
        self.amb = 0.5 * (amb['amb_up'] + amb['amb_dn'])
        self.fil = make_filaments(self.cover, self.patch)
        self.ftab = np.load(cached('cirF', (repr(FILAMENT), repr(CIRRUS), QMAX, NQ, NS, SIG0, NLEV, 1),
                                   lambda: filament_tables(self.fil)), mmap_mode='r')

    @staticmethod
    def tex(a, u, v):
        n = a.shape[0]
        return map_coordinates(a, np.stack([v * n, u * n]), order=1, mode='grid-wrap', output=np.float32)

    def _env(self, x, y):
        P = CIRRUS
        a = math.radians(P['wind_az'])
        x, y = x + P['origin'][0], y + P['origin'][1]
        u, v = x * math.sin(a) + y * math.cos(a), x * math.cos(a) - y * math.sin(a)
        L, W = P['warp1'][0] * 8, P['warp1'][1]
        u1 = u + W * self.tex(self.N, u / L + .13, v / L + .71)
        v1 = v + W * self.tex(self.N, u / L + .57, v / L + .29)
        return self.tex(self.N, u1 / (P['env_km'][0] * 8) + .21, v1 / (P['env_km'][1] * 8) + .64)

    def cover(self, x, y):
        """0..1: where the cirrus lives (same large patches for the veil, the filaments and the far field)."""
        return smoothstep(CIRRUS['env_lo'], CIRRUS['env_hi'], self._env(x, y))

    def patch(self, x, y, fam):
        Lp = FILAMENT['family_patch_km'] * 8
        return smoothstep(0.2, 0.9, self.tex(self.N, x / Lp + .17 + .31 * fam, y / Lp + .59 + .23 * fam))

    def filaments(self, x, y, fpc, mu, hx, hy):
        """Summed vertical optical depth of the filaments at world points (x, y).  fpc = pixel footprint
        across the line of sight (km), mu = sine of the elevation at the shell, (hx, hy) = horizontal view
        direction: together they give the footprint across each filament, which selects the blur level."""
        out = np.zeros(len(x))
        if len(x) == 0:
            return out
        for lam, amp in FILAMENT['warp']:          # the whole field bends together
            L = lam * 8
            x, y = (x + amp * self.tex(self.N, x / L + .41, y / L + .83),
                    y + amp * self.tex(self.N, x / L + .07, y / L + .29))
        bx0, bx1, by0, by1 = x.min(), x.max(), y.min(), y.max()
        fpa = fpc / mu
        lumps = [self.tex(self.N, x / (Ll * 8) + .66 + .21 * k, y / (Ll * 8) + .12 + .37 * k)
                 for k, (Ll, wl) in enumerate(FILAMENT['lumps'])]
        for i, f in enumerate(self.fil):
            x0, x1, y0, y1 = f['box']
            if x1 < bx0 or x0 > bx1 or y1 < by0 or y0 > by1:
                continue
            idx = np.flatnonzero((x > x0) & (x < x1) & (y > y0) & (y < y1))
            if idx.size == 0:
                continue
            dx, dy = x[idx] - f['hx'], y[idx] - f['hy']
            s = dx * f['sin'] + dy * f['cos']
            ok = (s > 0) & (s < f['L'])
            if not ok.any():
                continue
            idx, s, dx, dy = idx[ok], s[ok], dx[ok], dy[ok]
            w = np.interp(s, f['s'], f['w'])
            q = (dx * f['cos'] - dy * f['sin'] - np.interp(s, f['s'], f['c'])) / w
            for k, (lam, amp) in enumerate(FILAMENT['ragged']):
                amp = amp * (1 - 0.55 * f['rel'])   # in half-widths: broad bundles would otherwise swirl
                q = q + amp * self.tex(self.N, s / (lam * f['w0'] * 8) + 0.29 * i + 0.4 * k, q / (0.3 * lam * 8) + 0.53 * i)
            ok = np.abs(q) < QMAX
            if not ok.any():
                continue
            idx, s, q, w = idx[ok], s[ok], q[ok], w[ok]
            hn = hx[idx] * f['cos'] - hy[idx] * f['sin']
            ht = hx[idx] * f['sin'] + hy[idx] * f['cos']
            # looking along a bundle its fine structure is seen end-on (reads as a comb, or as speckle near
            # the horizon): drop part of it there
            along = FILAMENT['along_soft'] * smoothstep(0.55, 0.95, np.abs(ht))
            sq0 = 0.35 * np.hypot(fpa[idx] * hn, fpc[idx] * ht) / w
            sq = np.hypot(sq0, 0.16 * along)
            lev = np.clip(np.log2(np.maximum(sq, 1e-9) / SIG0) + 1, 0, NLEV - 1)
            coords = np.stack([lev, s * ((NS - 1) / f['L']), (q + QMAX) * ((NQ - 1) / (2 * QMAX))])
            dens = np.interp(s, f['s'], f['A']) * map_coordinates(self.ftab[i], coords, order=1, mode='nearest')
            fpn = sq0 * w / 0.35                    # pixel footprint across the filament, km
            vq = q * w
            mod = 0.0
            for k, (lu, lv, wgt) in enumerate(FILAMENT['fibre']):
                fade = 1 - smoothstep(lv / 40.0, lv / 12.0, fpn)
                fade = fade * (1 - along)
                mod = mod + wgt * fade * self.tex(self.R, s / lu + 0.137 * i + 0.31 * k, vq / lv + 0.618 * i)
            for k, (Ll, wl) in enumerate(FILAMENT['lumps']):
                # seen end-on and squashed by the low elevation, a lump is a short horizontal dash
                keep = 1 - along * smoothstep(0.04 * Ll, 0.25 * Ll, fpa[idx])
                mod = mod + wl * keep * lumps[k][idx]
            out[idx] += dens * np.exp(mod)
        return out

    def tau(self, x, y, fpc, mu, hx, hy):
        """Vertical optical depth at world position (x, y) km: a soft veil, the filaments that grow out of
        it and, far away, the streak-texture field.  See filaments() for the footprint arguments."""
        P, Q = CIRRUS, FILAMENT
        env = self._env(x, y)
        veil = Q['veil'] * smoothstep(Q['veil_lo'], Q['veil_hi'], env) ** 1.5
        r = np.hypot(x, y)
        far = smoothstep(Q['far_km'][0], Q['far_km'][1], r)
        tau = veil + self.filaments(x, y, fpc, mu, hx, hy) * (1 - (1 - Q['far_keep']) * far)
        idx = np.flatnonzero(far > 0)
        if idx.size:
            tau[idx] += far[idx] * self.tau_far(x[idx], y[idx], (fpc / mu)[idx])
        return tau

    def tau_far(self, x, y, fp):
        """The streak-texture field (only used beyond FILAMENT['far_km'], where it is squashed into the
        low bands above the horizon); fp = pixel footprint (km) used to fade out unresolved detail."""
        P = CIRRUS
        a = math.radians(P['wind_az'])
        x, y = x + P['origin'][0], y + P['origin'][1]
        u, v = x * math.sin(a) + y * math.cos(a), x * math.cos(a) - y * math.sin(a)
        L, W = P['warp1'][0] * 8, P['warp1'][1]          # the N tile holds ~8 blobs
        u1 = u + W * self.tex(self.N, u / L + .13, v / L + .71)
        v1 = v + W * self.tex(self.N, u / L + .57, v / L + .29)
        L, W = P['warp2'][0] * 8, P['warp2'][1]
        u2 = u1 + W * self.tex(self.N, u1 / L + .31, v1 / L + .88)
        v2 = v1 + W * self.tex(self.N, u1 / L + .77, v1 / L + .43)
        env = self.tex(self.N, u1 / (P['env_km'][0] * 8) + .21, v1 / (P['env_km'][1] * 8) + .64)
        clump = self.tex(self.N, u1 / (P['clump_km'][0] * 8) + .93, v1 / (P['clump_km'][1] * 8) + .15)
        cov = smoothstep(P['env_lo'], P['env_hi'], env) * \
            (P['clump_floor'] + (1 - P['clump_floor']) * smoothstep(P['clump_lo'], P['clump_hi'], clump))
        su, sv = STREAK['period']
        k = P['streak2']
        s = self.tex(self.S, u2 / su, v2 / sv) + P['streak2_w'] * self.tex(self.S, u2 / (su * k) + .37, v2 / (sv * k) + .61)
        s = s / (1 + s)                                  # generating heads stay translucent (thick ice goes grey)
        Lf = P['fibre_var_km'] * 8
        strength = 0.35 + 0.65 * smoothstep(-0.8, 0.8, self.tex(self.N, u1 / Lf + .49, v1 / Lf + .07))
        mod = 0.0
        for lu, lv, w in P['fibre']:
            fade = 1 - smoothstep(0.25 * lv, 0.8 * lv, fp)
            mod = mod + w * fade * self.tex(self.R, u2 / lu, v2 / lv)
        dens = (P['veil'] + s) * np.exp(strength * mod)
        q = (dens - P['erode'] * (1 - cov)) / P['soft']
        return P['tau'] * cov * P['soft'] * (np.maximum(q, 0) + np.log1p(np.exp(-np.abs(q))))     # softplus

    def layer(self, d, fp_per_km):
        """Premultiplied radiance (before aerial perspective), alpha and distance for rays d (N,3)."""
        P = CIRRUS
        dz = d[:, 2]
        cq = (1 - dz * dz) / (2 * RE)
        mu = np.sqrt(dz * dz + 4 * cq * (P['alt'] - CAM_H))      # sine of the local elevation at the shell
        t = (-dz + mu) / (2 * cq)
        x, y = d[:, 0] * t, d[:, 1] * t
        hh = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
        tv = self.tau(x, y, t * fp_per_km, mu, d[:, 0] / hh, d[:, 1] / hh)
        mu0 = SUN[2] + (x * SUN[0] + y * SUN[1]) / RE
        c = d @ SUN

        def f(tau):      # single-scattering transmission through a slab, per unit phase and irradiance
            a = 1 / mu0 - 1 / mu
            a = np.where(np.abs(a) < 1e-5, 1e-5, a)
            return np.exp(-tau / mu) / mu * (-np.expm1(-a * tau) / a)
        alpha = -np.expm1(-tv / mu)
        ka, kw = ICE_MS
        s = phase_ice(c) * f(tv) + alpha * kw * (0.7 * hg(0.6, c) + 0.3 / (4 * math.pi)) * f(ka * tv) / ka
        pm = self.e_sun * s[:, None] + self.amb * alpha[:, None]
        return pm, alpha, t


_CIR = {}


def _cirrus_init(params, streak, filament):
    CIRRUS.clear()
    CIRRUS.update(params)
    STREAK.clear()
    STREAK.update(streak)
    FILAMENT.clear()
    FILAMENT.update(filament)
    atm = Atmosphere()
    _CIR.update(cirrus=Cirrus(atm), aerial=Aerial(atm))


def _cirrus_band(job):
    kind, xs, ys, fp, ss, py = job
    return render_cirrus_band(_CIR['cirrus'], view_dirs if kind == 'view' else refl_dirs, xs, ys, _CIR['aerial'], fp, ss, py)


def render_cirrus_band(cirrus, dirs_fn, xs, ys, aerial, fp, ss, py):
    sx, sy = ss
    subx, suby = (np.arange(sx) + .5) / sx - .5, (np.arange(sy) + .5) / sy - .5
    px = abs(xs[1] - xs[0])
    H, W = len(ys), len(xs)
    pm = np.zeros((H, W, 3))
    al = np.zeros((H, W))
    for oy in suby:
        for ox in subx:
            d = dirs_fn(xs + ox * px, ys + oy * py).reshape(-1, 3)
            c, a, t = cirrus.layer(d, fp)
            T, S = aerial.lookup(d, t)
            pm += (c * T + S * a[:, None]).reshape(H, W, 3)
            al += a.reshape(H, W)
    pm /= sx * sy
    al /= sx * sy
    return (pm / np.maximum(al, 1e-6)[..., None]).astype(np.float32), al.astype(np.float32)


def render_cirrus(cirrus, dirs_fn, xs, ys, aerial, scale, ppv, ss=(3, 6), pool=None, rows=10):
    """Straight RGB (H,W,3) and alpha (H,W) of the high cloud, including aerial perspective.
    With a pool (see cirrus_pool) the image is rendered in bands of `rows` rows in parallel."""
    fp = 1.0 / (F * ppv * scale)
    py = abs(ys[1] - ys[0])
    kind = 'view' if dirs_fn is view_dirs else 'refl'

    def samples(yb):        # the sheet is squashed towards the horizon: more samples per pixel down there
        dz = dirs_fn(np.zeros(1), np.array([np.abs(yb).min()]))[0, 0, 2]
        return ss[0], ss[1] * (1 if dz > 0.05 else 2 if dz > 0.02 else 3)
    jobs = [(kind, xs, ys[r:r + rows], fp, samples(ys[r:r + rows]), py) for r in range(0, len(ys), rows)]
    if pool is None:
        parts = [render_cirrus_band(cirrus, dirs_fn, *j[1:3], aerial, *j[3:]) for j in jobs]
    else:
        parts = pool.map(_cirrus_band, jobs, chunksize=1)
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def cirrus_pool(workers):
    import multiprocessing as mp
    return mp.get_context('spawn').Pool(workers, initializer=_cirrus_init, initargs=(dict(CIRRUS), dict(STREAK), dict(FILAMENT)))


def debug_cirrus(cirrus, path, span=320.0, n=1000):
    """Top-down map of the vertical optical depth (camera at bottom centre, forward = up)."""
    xs = np.linspace(-span, span, 2 * n)
    ys = np.linspace(span, 0, n)
    X, Y = np.meshgrid(xs, ys)
    x, y = X.ravel(), Y.ravel()
    r = np.maximum(np.hypot(x, y), 1e-6)
    t = cirrus.tau(x, y, np.full(x.size, span / n), np.ones(x.size), x / r, y / r).reshape(n, 2 * n)
    Image.fromarray((np.clip(t / 1.0, 0, 1) ** 0.5 * 255).astype(np.uint8)).save(path)
    return t


# ----------------------------------------------------------------------------- rendering
def render_cumulus(pool, dirs_fn, xs, ys, aerial, scale, ppv, ss=1, chunk=60000):
    """Low cumulus for the image grid (xs, ys) with ss x ss supersampling: straight RGB (H,W,3)
    including aerial perspective, and alpha (H,W)."""
    if ss > 1:
        sub = (np.arange(ss) + .5) / ss - .5
        xs = (xs[:, None] + sub[None, :] * (xs[1] - xs[0])).reshape(-1)
        ys = (ys[:, None] + sub[None, :] * (ys[1] - ys[0])).reshape(-1)
    d = dirs_fn(xs, ys)
    H, W = d.shape[:2]
    flat = d.reshape(-1, 3)
    # only rays that can meet the cloud slab beyond the near limit are marched
    cand = np.flatnonzero(flat[:, 2] * F < (FIELD['ytop_limit'] + 2.0) * flat[:, 1])
    order = cand[np.random.default_rng(SEED).permutation(len(cand))]
    fp = 1.0 / (F * ppv * scale * ss)
    jobs = [(flat[order[i:i + chunk]], SEED + 1000 + i, fp) for i in range(0, len(order), chunk)]
    col = np.zeros((len(flat), 3), np.float32)
    alpha = np.zeros(len(flat), np.float32)
    dist = np.zeros(len(flat), np.float32)
    for n, (i, (c, a, ds)) in enumerate(zip(range(0, len(order), chunk), pool.imap(march_chunk, jobs))):
        sel = order[i:i + chunk]
        col[sel], alpha[sel], dist[sel] = c, a, ds
        print(f'\r  cumulus {n + 1}/{len(jobs)}', end='', flush=True)
    print()
    hit = alpha > 1e-4
    pm = np.zeros((len(flat), 3), np.float32)
    if hit.any():
        T, S = aerial.lookup(flat[hit], dist[hit] / alpha[hit])
        pm[hit] = col[hit] * T + S * alpha[hit, None]
    pm, alpha = pm.reshape(H, W, 3), alpha.reshape(H, W)
    if ss > 1:
        pm = pm.reshape(H // ss, ss, W // ss, ss, 3).mean((1, 3))
        alpha = alpha.reshape(H // ss, ss, W // ss, ss).mean((1, 3))
    return pm / np.maximum(alpha, 1e-6)[..., None], alpha


def bleed_below_horizon(layer, ys, px_per_vh):
    """Rows below the horizon (y < 0) all look along the same clamped ray, so clouds standing on the
    horizon would repeat downward as vertical stripes.  Replace them with the horizon row blurred
    sideways, wider the further down: a smooth bleed margin for whatever blends the sea into the sky."""
    rgb, a = layer
    below = np.flatnonzero(ys < 0)
    if len(below) == 0 or (ys >= 0).sum() == 0:
        return layer
    ref = np.flatnonzero(ys >= 0)[np.argmin(ys[ys >= 0])]
    src = np.concatenate([rgb[ref], a[ref][:, None]], axis=1).astype(np.float64)
    rgb, a = rgb.copy(), a.copy()
    for i in below:
        sig = (0.4 + 5.0 * abs(ys[i])) * px_per_vh
        b = gaussian_filter1d(src, sig, axis=0, mode="nearest")
        rgb[i], a[i] = b[:, :3], b[:, 3]
    return rgb, a


def composite(clear, layers):
    """layers[0] over layers[1] over ... over clear; each layer = (straight rgb, alpha) or None."""
    img = clear
    for layer in layers[::-1]:
        if layer is not None:
            rgb, a = layer
            img = img * (1 - a[..., None]) + rgb * a[..., None]
    return img


def straight(rgb, a, clear):
    """RGBA with straight alpha; where the cloud is absent the colour falls back to the sky so
    that resampling never drags in black."""
    f = np.clip(a / 2e-3, 0, 1)[..., None]
    return np.concatenate([rgb * f + clear * (1 - f), a[..., None]], -1).astype(np.float32)


# ----------------------------------------------------------------------------- output helpers
def aces(x):
    return np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def tonemap(lin, exposure=EXPOSURE):
    x = aces(np.maximum(lin, 0) * exposure)
    s = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return (np.clip(s, 0, 1) * 255 + .5).astype(np.uint8)


def save_png(path, lin, up=1):
    im = Image.fromarray(tonemap(lin))
    if up != 1:
        im = im.resize((int(round(im.width * up)), int(round(im.height * up))), Image.LANCZOS)
    im.save(path)


def crop(img, xs, ys, c=CROP):
    return img[(ys >= c['y0']) & (ys <= c['y1'])][:, (xs >= c['x0']) & (xs <= c['x1'])]


def write_sun_json(out, amb, cumulus=False):
    sun = dict(
        direction_right_forward_up=SUN.tolist(), azimuth_deg=SUN_AZ, elevation_deg=SUN_EL,
        image_xy_vh=[F * math.tan(_az), F * math.tan(_el) / math.cos(_az)],
        sun_irradiance_sea_level=amb['e_sun_sea'].tolist(),
        sky_irradiance_horizontal_sea_level=amb['e_sky_sea'].tolist(),
        sky_mean_radiance=amb['sky_mean_sea'].tolist(),
        units='linear sRGB (D65 primaries, camera white-balanced to 5500 K); radiance unit = white diffuse '
              'surface facing the TOA sun; irradiances are in the matching unit (radiance*pi for a Lambertian white)',
        view=dict(VIEW, size_px=[int(round((VIEW['x1'] - VIEW['x0']) * VIEW['ppv'])), int(round((VIEW['y1'] - VIEW['y0']) * VIEW['ppv']))]),
        refl=dict(REFL, size_px=[int(round((REFL['x1'] - REFL['x0']) * REFL['ppv'])), int(round(REFL['y1'] * REFL['ppv']))]),
        preview_exposure=EXPOSURE, preview_tonemap='sRGB_OETF(ACES_Narkowicz(exposure*x))',
        layers=LAYER_NOTE, cumulus=bool(cumulus))
    (out / 'sun.json').write_text(json.dumps(sun, indent=2))


def setup_cumulus(amb):
    """Builds (or finds in the cache) the noise volumes and field maps; returns the worker info."""
    import hashlib
    paths = dict(A=cached('texA', ('a', SEED), lambda: make_tex_a(SEED + 11)),
                 B=cached('texB', ('b', SEED), lambda: make_tex_b(SEED + 21)),
                 P=cached('texP', ('p', SEED), lambda: fbm3(128, 3.4, SEED + 31)))
    fk = hashlib.md5(repr((FIELD, CLOUD['wa'], CLOUD['base'], CLOUD['shear'], F, CAM_H, 3)).encode()).hexdigest()[:10]
    if not all((CACHE / f'field{n}-{fk}.npy').exists() for n in FIELD_MAPS):
        for old in CACHE.glob('field*.npy'):
            old.unlink()
        f = make_field()
        for n in FIELD_MAPS:
            np.save(CACHE / f'field{n}-{fk}.npy', f[n])
        (OUT / 'preview').mkdir(parents=True, exist_ok=True)
        debug_field(f['S'], OUT / 'preview' / 'cumulus_map.png')
    for n in FIELD_MAPS:
        paths[n] = str(CACHE / f'field{n}-{fk}.npy')
    return dict(paths=paths, **{k: amb[k].tolist() for k in ('e_sun', 'amb_up', 'amb_dn', 'amb_side')})


LAYER_NOTE = ('compositing order: view_clouds_near OVER view_clouds_far OVER view_clear. far = high cirrus sheet at '
              '9.5 km (the only cloud by default). near = distant low cumulus, alpha 0 everywhere unless sky.py was '
              'run with --cumulus. Both are straight (non-premultiplied) RGBA and already contain aerial perspective; '
              'straight cirrus colours near the sun exceed 1, premultiply before quantising.')


def main():
    import multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument('--preview', action='store_true', help='quarter resolution, written to build/sky/preview/')
    ap.add_argument('--scale', type=float, default=None)
    ap.add_argument('--only', default='all', choices=('all', 'view', 'refl', 'clear'))
    ap.add_argument('--cumulus', action='store_true', help='add the distant cumulus layer (off by default: it does not pass for a photograph)')
    ap.add_argument('--no-cirrus', action='store_true')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 1))
    ap.add_argument('--window', default=None, help='x0,x1,y0,y1 (vh): render only this part of the view to preview/<tag>.png')
    ap.add_argument('--tag', default='window')
    ap.add_argument('--ss', type=int, default=None, help='cumulus supersampling per axis (default 3 at full scale, 1 otherwise)')
    ap.add_argument('--noaerial', action='store_true', help='debug: skip aerial perspective')
    args = ap.parse_args()
    scale = args.scale or (0.25 if args.preview else 1.0)
    if args.ss is None:
        args.ss = 3 if (scale == 1.0 and not args.window) else 1
    args.no_cumulus = not args.cumulus
    if args.only == 'clear':
        args.no_cumulus = args.no_cirrus = True
    out = OUT if scale == 1.0 else OUT / 'preview'
    (OUT / 'preview').mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lap = lambda s: print(f'[{time.time() - t0:6.1f}s] {s}', flush=True)

    atm = Atmosphere()
    amb = ambient_light(atm)
    aerial = Aerial(atm)
    if args.noaerial:
        aerial.lookup = lambda d, t: (np.ones((len(d), 3)), np.zeros((len(d), 3)))
    lap('atmosphere ready')
    cirrus = None if args.no_cirrus else Cirrus(atm)
    cpool = None if args.no_cirrus else cirrus_pool(args.workers)
    pool = None
    if not args.no_cumulus:
        info = setup_cumulus(amb)
        pool = mp.get_context('spawn').Pool(args.workers, initializer=_init_worker, initargs=(info,))
    lap('cloud fields ready')

    def render(kind, proj, sc, ss):
        dirs_fn = view_dirs if kind == 'view' else refl_dirs
        xs, ys = grid(proj, kind, sc)
        clear = clear_sky(atm, kind, xs, ys)
        cum = cir = None
        if cirrus is not None:
            cir = render_cirrus(cirrus, dirs_fn, xs, ys, aerial, sc, proj['ppv'], pool=cpool)
            lap(f'{kind} cirrus: alpha mean {cir[1].mean():.3f} max {cir[1].max():.3f}')
        if pool is not None:
            cum = render_cumulus(pool, dirs_fn, xs, ys, aerial, sc, proj['ppv'], ss=ss)
            lap(f'{kind} cumulus: alpha mean {cum[1].mean():.3f}')
        if kind == 'view':
            cir = cir and bleed_below_horizon(cir, ys, proj['ppv'] * sc)
            cum = cum and bleed_below_horizon(cum, ys, proj['ppv'] * sc)
        return xs, ys, clear, cum, cir

    try:
        if args.window:
            x0, x1, y0, y1 = (float(v) for v in args.window.split(','))
            xs, ys, clear, cum, cir = render('view', dict(x0=x0, x1=x1, y0=y0, y1=y1, ppv=VIEW['ppv']), args.scale or 1.0, args.ss)
            full = composite(clear, [cum, cir])
            save_png(OUT / 'preview' / f'{args.tag}.png', full, up=min(4, max(1, int(round(1780 / full.shape[1])))))
            lap(f'window {full.shape} -> preview/{args.tag}.png')
            return
        out.mkdir(parents=True, exist_ok=True)
        if args.only in ('all', 'view', 'clear'):
            xs, ys, clear, cum, cir = render('view', VIEW, scale, args.ss)
            full = composite(clear, [cum, cir])
            empty = (clear, np.zeros(clear.shape[:2], np.float32))
            np.save(out / 'view_clear.npy', clear)
            np.save(out / 'view_clouds_near.npy', straight(*(cum or empty), clear))
            np.save(out / 'view_clouds_far.npy', straight(*(cir or empty), clear))
            save_png(out / 'view_preview.png', full)
            save_png(out / 'view_preview_crop.png', crop(full, xs, ys), up=1 / scale)
            save_png(out / 'view_clear.png', clear)
            print('  view: clear %.3f..%.3f, composite %.3f..%.3f' % (clear.min(), clear.max(), full.min(), full.max()))
        if args.only in ('all', 'refl', 'clear'):
            xr, yr, rclear, cum, cir = render('refl', REFL, scale, args.ss)
            rfull = composite(rclear, [cum, cir]).astype(np.float32)
            np.save(out / 'refl.npy', rfull)
            save_png(out / 'refl_preview.png', rfull[::-1])
            print('  refl: %.3f..%.3f' % (rfull.min(), rfull.max()))
        write_sun_json(out, amb, cumulus=pool is not None)
        lap('done -> %s' % out)
    finally:
        for q in (pool, cpool):
            if q is not None:
                q.close()
                q.join()


if __name__ == '__main__':
    main()
