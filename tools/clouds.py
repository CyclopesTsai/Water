#!/usr/bin/env python3
"""Moving cirrus: what build.py needs to draw the high cloud as a layer that drifts overhead.

sky.py describes the cirrus as a field of vertical optical depth on a shell 9.5 km up and renders one frame of
it. Here the same field is written out as a square tile, aligned with the view, that repeats seamlessly (the page slides it across a
ceiling plane, so perspective makes near cloud move faster than far cloud), and the light of the cloud is
tabulated against optical depth for every direction of the view (the page's filter turns optical depth into
colour, so a cloud brightens as it drifts toward the sun).

    .venv/bin/python tools/clouds.py            # tile + light tables -> textures/cloud.webp, build/clouds/
    .venv/bin/python tools/clouds.py --preview  # quick, low resolution
"""
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sky

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'build' / 'clouds'
TEX = ROOT / 'textures'

TILE_KM = 256.0                # the field repeats on this square
TILE_PX = 4096
BLEND_KM = 44.0                # opposite edges are cross-faded over this width
TAU_MAX = 1.3                  # the tile stores sqrt(tau / TAU_MAX)
TAUS_MAX = 5.0                 # largest slant optical depth the light tables cover
DRIFT_AZ = sky.CIRRUS['wind_az'] + 180.0      # the cloud moves toward this azimuth (heads first, streaks trailing)
# where the tile is cut from the field (km) and how it is populated: composition control
ORIGIN = (0.0, 0.0)
FIL = dict(count=330, seed=11)
# the look of the streaks, where it differs from the still sky of sky.py: a sheet that drifts past is seen from
# many sides, and one that is all straight parallel lines reads as a scrolling texture
LOOK = dict(heading_jitter=7.0, families=((0.0, 0.55), (23.0, 0.25), (-19.0, 0.20)), family_patch_km=80.0,
            meander=(0.036, 0.020), hook=(0.8, 6.0), length_km=(25.0, 170.0), silk=0.22,
            warp=((150.0, 7.0), (38.0, 1.2)))


def setup():
    """sky.py's cirrus, with filaments all over the tile and no far-field substitute."""
    half = (TILE_KM + BLEND_KM) / 2 * math.sqrt(2) + 60
    sky.FILAMENT.update(region=(ORIGIN[0] - half, ORIGIN[0] + half, ORIGIN[1] - half, ORIGIN[1] + half),
                        far_km=(1e8, 2e8), count=FIL['count'], seed=FIL['seed'])
    if '--plain' not in sys.argv:
        sky.FILAMENT.update(LOOK)


def across():
    """unit vector across the streaks, in the world (x right, y along the optical axis)."""
    a = math.radians(DRIFT_AZ)
    return np.array([math.cos(a), -math.sin(a)])


def _rows(job):
    us, vs, cell = job
    c = sky._CIR['cirrus']
    ev = across()
    U, V = np.meshgrid(us, vs)
    # columns run to the right, rows toward the camera: the way the page lays the tile on its ceiling plane
    x, y = ORIGIN[0] + U.ravel(), ORIGIN[1] - V.ravel()
    n = x.size
    # footprint of one texel, seen from straight below and across the streaks: nothing is dropped as end-on
    t = c.tau(x, y, np.full(n, cell), np.ones(n), np.full(n, ev[0]), np.full(n, ev[1]))
    return t.reshape(U.shape).astype(np.float32)


def make_tile(n, workers):
    import multiprocessing as mp
    cell = TILE_KM / n
    m = int(round(BLEND_KM / cell))
    us = (np.arange(n + m) + .5) * cell - (TILE_KM + BLEND_KM) / 2
    jobs = [(us, us[r:r + 48], cell) for r in range(0, n + m, 48)]
    with mp.get_context('spawn').Pool(workers, initializer=sky._cirrus_init,
                                      initargs=(dict(sky.CIRRUS), dict(sky.STREAK), dict(sky.FILAMENT))) as pool:
        t = np.concatenate(pool.map(_rows, jobs, chunksize=1))
    # seamless: the strip beyond each far edge is the same weather as the strip inside the near edge
    w = (np.arange(m) + .5) / m
    w = w * w * (3 - 2 * w)
    t = np.concatenate([t[:, :m] * w + t[:, n:] * (1 - w), t[:, m:n]], 1)
    t = np.concatenate([t[:m] * w[:, None] + t[n:] * (1 - w[:, None]), t[m:n]], 0)
    return t


def far_image(tau, k=4):
    """the tile squashed along the view, for the far planes: there a screen pixel covers far more cloud along
    the view than across it, and the browser should not be the one to average it."""
    t = tau.astype(np.float64).reshape(tau.shape[0] // k, k, -1).mean(1)
    v = np.sqrt(np.clip(t / TAU_MAX, 0, 1)) * 255
    Image.fromarray(np.clip(v + np.random.default_rng(8).random(v.shape), 0, 255).astype(np.uint8)).save(TEX / 'cloudf.webp', quality=92, method=6)


def light_tables(nx, ny, nk):
    """Linear radiance of the view for a cloud of slant optical depth taus[k] in every direction:
    L[row, col, k, rgb], with row 0 at the top as in sky.VIEW; and the sine of the elevation at the shell."""
    atm = sky.Atmosphere()
    aerial = sky.Aerial(atm)
    amb = sky.ambient_light(atm, h=sky.CIRRUS['alt'])
    e_sun, ambient = amb['e_sun'], 0.5 * (amb['amb_up'] + amb['amb_dn'])
    V = sky.VIEW
    xs = V['x0'] + (np.arange(nx) + .5) / nx * (V['x1'] - V['x0'])
    ys = V['y1'] - (np.arange(ny) + .5) / ny * (V['y1'] - V['y0'])
    clear = sky.clear_sky(atm, 'view', xs, ys, stride=4)
    d = sky.view_dirs(xs, ys).reshape(-1, 3)
    dz = d[:, 2]
    cq = (1 - dz * dz) / (2 * sky.RE)
    mu = np.sqrt(dz * dz + 4 * cq * (sky.CIRRUS['alt'] - sky.CAM_H))
    t = (-dz + mu) / (2 * cq)
    x, y = d[:, 0] * t, d[:, 1] * t
    mu0 = sky.SUN[2] + (x * sky.SUN[0] + y * sky.SUN[1]) / sky.RE
    c = d @ sky.SUN
    T, S = aerial.lookup(d, t)
    taus = TAUS_MAX * (np.arange(nk) / (nk - 1)) ** 2
    L = np.zeros((ny * nx, nk, 3), np.float32)
    ka, kw = sky.ICE_MS
    a_ = 1 / mu0 - 1 / mu
    a_ = np.where(np.abs(a_) < 1e-5, 1e-5, a_)
    f = lambda tau: np.exp(-tau / mu) / mu * (-np.expm1(-a_ * tau) / a_)
    for k, ts in enumerate(taus):
        tv = ts * mu                                   # vertical optical depth
        alpha = -np.expm1(-ts)
        s = sky.phase_ice(c) * f(tv) + alpha * kw * (0.7 * sky.hg(0.6, c) + 0.3 / (4 * math.pi)) * f(ka * tv) / ka
        pm = e_sun * s[:, None] + ambient * alpha
        L[:, k] = clear.reshape(-1, 3) * (1 - alpha) + pm * T + S * alpha
    return dict(L=L.reshape(ny, nx, nk, 3), mu=mu.reshape(ny, nx).astype(np.float32), taus=taus.astype(np.float32),
                xs=xs.astype(np.float32), ys=ys.astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preview', action='store_true')
    ap.add_argument('--plain', action='store_true', help="sky.py's own streak parameters")
    ap.add_argument('--only', default='all', choices=('all', 'tile', 'light'))
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 1))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    setup()
    if args.only in ('all', 'tile'):
        n = 768 if args.preview else TILE_PX
        tau = make_tile(n, args.workers)
        print(f'[{time.time() - t0:5.0f}s] tile {tau.shape}: tau mean {tau.mean():.3f}, median {np.median(tau):.3f}, '
              f'99% {np.percentile(tau, 99):.2f}, max {tau.max():.2f}; over 0.03: {np.mean(tau > .03):.0%}')
        v = np.sqrt(np.clip(tau / TAU_MAX, 0, 1)) * 255
        rng = np.random.default_rng(7)
        img = Image.fromarray(np.clip(v + rng.random(v.shape), 0, 255).astype(np.uint8))
        if args.preview:
            img.save(OUT / 'tile_preview.png')
        else:
            np.save(OUT / 'tau.npy', tau.astype(np.float16))
            img.save(TEX / 'cloud.webp', quality=92, method=6)
            far_image(tau)
            img.resize((1024, 1024), Image.LANCZOS).save(OUT / 'tile_preview.png')
            print(f'textures/cloud.webp {os.path.getsize(TEX / "cloud.webp") / 1e6:.2f} MB')
    if args.only in ('all', 'light'):
        V = sky.VIEW
        r = light_tables(int(V['x1'] - V['x0']) * (1 if args.preview else 3), int(V['y1'] - V['y0']) * (1 if args.preview else 3), 24)
        np.savez(OUT / ('light_preview.npz' if args.preview else 'light.npz'), **r)
        print(f'[{time.time() - t0:5.0f}s] light tables {r["L"].shape}')
    json.dump(dict(tile_km=TILE_KM, tau_max=TAU_MAX, taus_max=TAUS_MAX, alt_km=sky.CIRRUS['alt'], drift_az=DRIFT_AZ),
              open(OUT / 'clouds.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
