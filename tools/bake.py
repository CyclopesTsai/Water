"""Bakes the wave slope textures into textures/ (run before build.py).

    .venv/bin/python tools/bake.py            # all of them
    .venv/bin/python tools/bake.py a1 c2      # only these

Wave slope textures: R = cross slope, G and B = slope toward the viewer (quantised half a level apart). Lossless PNG."""
import json
import math
import sys
import numpy as np
from PIL import Image
from pathlib import Path
from scipy.ndimage import map_coordinates
from scene import *

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'textures'
OUT.mkdir(exist_ok=True)
(ROOT / 'build').mkdir(exist_ok=True)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def wave(L, seed):
    rng = np.random.default_rng(seed)
    T = L['tile']
    fx = np.fft.fftfreq(NX, 1 / NX)
    fy = np.fft.fftfreq(NY, 1 / NY)
    KX, KY = np.meshgrid(fx * 2 * math.pi / T, fy * 2 * math.pi / T)     # rad / m
    K = np.hypot(KX, KY); K[0, 0] = 1
    lam = 2 * math.pi / K
    band = smoothstep(L['lmin'] * .8, L['lmin'] * 1.15, lam) * (1 - smoothstep(L['lmax'] * .85, L['lmax'] * 1.25, lam))
    delta = (np.arctan2(KX, KY) - math.radians(L['heading']) + math.pi) % (2 * math.pi) - math.pi
    D = np.clip(np.cos(delta / 2), 0, None) ** (2 * L['spread'] * 2)
    # equal slope variance per octave: |h_k| ~ k^-2 (slope ~ k^-1, 2-D measure k dk)
    A = (rng.normal(size=K.shape) + 1j * rng.normal(size=K.shape)) * band * D * K ** -2.0
    A[0, 0] = 0
    f = lambda S: np.fft.ifft2(S).real
    hx, hy, b = f(1j * KX * A), f(1j * KY * A), f(K * A)                 # slopes, |k| h
    dx, dy = f(1j * KX / K * A), f(1j * KY / K * A)                      # horizontal displacement, div = -b
    sb = b.std()
    c = L['chop'] / sb
    # texel pitch in metres
    px, py = T / NX, T / NY
    jj, ii = np.mgrid[0:NY, 0:NX].astype(float)
    x, y = ii.copy(), jj.copy()
    samp = lambda a, x, y: map_coordinates(a, [y, x], order=1, mode='grid-wrap')
    for _ in range(8):
        x = ii - c * samp(dx, x, y) / px
        y = jj - c * samp(dy, x, y) / py
    J = np.maximum(.25, 1 - c * samp(b, x, y))
    ox, oy = -samp(hx, x, y) / J, -samp(hy, x, y) / J
    if L.get('patch'):
        # ripples come in patches: modulate their strength with a smooth periodic field
        P = (rng.normal(size=K.shape) + 1j * rng.normal(size=K.shape)) * np.exp(-(K * T / (2 * math.pi) / 4.5) ** 2)
        P[0, 0] = 0
        p = f(P); p /= p.std()
        env = np.clip(1 + L['patch'] * p, .12, None)
        ox, oy = ox * env, oy * env
    s2 = math.hypot(ox.std(), oy.std())
    comp = lambda v: .5 + SOFT * np.tanh(v / s2 * STD / SOFT)
    # R: cross slope. G and B: the same slope toward the viewer, quantised half a level apart,
    # so their mean carries an extra bit and stays neutral under colour management.
    r = comp(ox) * 255 + (rng.random(ox.shape) - rng.random(ox.shape)) * .5
    gb = comp(oy) * 255 + (rng.random(ox.shape) - rng.random(ox.shape)) * .35
    rgb = np.stack([np.floor(r + .5), np.floor(gb + .25), np.floor(gb + .75)], -1)
    if L['draw']:
        Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(OUT / f"{L['name']}.png", optimize=True)
    w = (np.abs(A) * K) ** 2
    kmean = (w * K).sum() / w.sum()
    return dict(fy=float(oy.std() / s2), fx=float(ox.std() / s2), lam=float(2 * math.pi / kmean),
                skew=float(((oy / oy.std()) ** 3).mean()))


def slick():
    """A tile of slicks: gray that the page lays over the finest wave planes (and over the sparkle noise), opaque
    where the ripples are damped. The gray leans a few levels toward 'tilted away': glassy water mirrors lower sky."""
    rng = np.random.default_rng(SLICK['seed'])
    T = SLICK['tile']
    KX, KY = np.meshgrid(np.fft.fftfreq(NX, 1 / NX) * 2 * math.pi / T, np.fft.fftfreq(NY, 1 / NY) * 2 * math.pi / T)
    a = math.radians(SLICK['along'])
    kp, kq = KX * math.sin(a) + KY * math.cos(a), KX * math.cos(a) - KY * math.sin(a)      # along the wind, across it
    k = np.hypot(kp * SLICK['stretch'], kq); k[0, 0] = 1
    amp = k ** -1.4 * np.exp(-(k * T / (2 * math.pi) / 80) ** 2) * (1 - np.exp(-(k * T / (2 * math.pi) / 5) ** 2))
    amp[0, 0] = 0
    n = np.fft.ifft2((rng.normal(size=k.shape) + 1j * rng.normal(size=k.shape)) * amp).real
    n /= n.std()
    t = np.quantile(n, 1 - SLICK['cover'])
    m = smoothstep(t - .08, t + .14, n) * SLICK['depth']                    # a fairly sharp border, as a film has
    print(f'slick: {100 * (m > .05).mean():.0f}% of the water, mean damping {m.mean():.2f}')
    # the wave planes drawn after the slicks thin them out: only this share of the gray's offset reaches the buffer
    share = sum(L['sigma'] for L in LAYERS if L['band'] in 'ab') / sum(L['sigma'] for L in LAYERS)
    g = 128 - SLICK['lift'] / share
    img = np.stack([np.full(m.shape, 128.), np.full(m.shape, g), np.full(m.shape, g), m * 255 + rng.random(m.shape) - .5], -1)
    Image.fromarray(np.clip(img + .5, 0, 255).astype(np.uint8), 'RGBA').save(OUT / 'slick.png', optimize=True)


if __name__ == '__main__':
    if len(sys.argv) == 1 or 'slick' in sys.argv[1:]:
        slick()
    meta = {}
    for i, L in enumerate(LAYERS):
        if len(sys.argv) > 1 and L['name'] not in sys.argv[1:]:
            continue
        meta[L['name']] = wave(L, 300 + i)
        print(L['name'], L['tile'], {k: round(v, 3) for k, v in meta[L['name']].items()})
    p = ROOT / 'build' / 'waves.json'             # measured anisotropy of every texture, read by build.py
    old = json.load(open(p)) if p.exists() else {}
    old.update(meta)
    json.dump(old, open(p, 'w'), indent=1)
