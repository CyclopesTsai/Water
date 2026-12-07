#!/usr/bin/env python3
"""烘焙 textures/ 裡的所有紋理。需要 numpy、scipy、pillow。

    python3 tools/bake.py            # 全部重新產生
    python3 tools/bake.py clouds     # 只產生指定的紋理

波浪：用海洋波譜（k^-2 的振幅）在頻域產生隨機波，FFT 回空間域，天生無縫。
每張紋理只含朝同一方向前進的波，所以 CSS 把它往該方向平移就是正確的波動；
多張紋理線性疊加，就是不同方向的波互相干涉。
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

OUT = Path(__file__).resolve().parent.parent / 'textures'
N = 1024


def modes(n=N):
    f = np.fft.fftfreq(n, 1 / n)
    kx, ky = np.meshgrid(f, f)
    return kx, ky, np.hypot(kx, ky)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def field(spectrum):
    return np.fft.ifft2(spectrum).real * spectrum.size


def spectrum(seed, heading, spread, lo, hi, power=2.0, n=N):
    """heading 是前進方向（度），0 為 +y（朝鏡頭）；lo、hi 是每張紋理的週期數。"""
    rng = np.random.default_rng(seed)
    kx, ky, k = modes(n)
    k = np.where(k == 0, 1, k)
    delta = (np.arctan2(kx, ky) - np.radians(heading) + np.pi) % (2 * np.pi) - np.pi
    directional = np.clip(np.cos(delta), 0, None) ** spread
    band = smoothstep(lo * .7, lo * 1.3, k) * (1 - smoothstep(hi * .7, hi * 1.3, k))
    noise = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return noise * directional * band * k ** -power


def displacement(H):
    """Gerstner 式水平位移的方向場，標準差正規化為 1 像素。

    水面上的點往波峰聚攏（h = cos kx 時位移是 -sin kx），波峰才會變尖；
    位移方向反過來的話，變尖的會是波谷。
    """
    kx, ky, k = modes(H.shape[0])
    k = np.where(k == 0, 1, k)
    dx = field(1j * kx / k * H)
    dy = field(1j * ky / k * H)
    norm = np.hypot(dx, dy).std()
    return dx / norm, dy / norm


def jacobian(dx, dy):
    """位移後的面積比：越接近 0 表示波面越接近折疊，也就是浪頭要碎的地方。"""
    xx = (np.roll(dx, -1, 1) - np.roll(dx, 1, 1)) / 2
    yy = (np.roll(dy, -1, 0) - np.roll(dy, 1, 0)) / 2
    xy = (np.roll(dx, -1, 0) - np.roll(dx, 1, 0)) / 2
    yx = (np.roll(dy, -1, 1) - np.roll(dy, 1, 1)) / 2
    return (1 + xx) * (1 + yy) - xy * yx


def sharpness(H, wanted, floor=.15):
    """在波面不折疊（Jacobian 最小值不低於 floor）的前提下，盡量接近想要的尖銳度。"""
    dx, dy = displacement(H)
    if jacobian(dx * wanted, dy * wanted).min() >= floor:
        return wanted
    lo, hi = 0., wanted
    for _ in range(24):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if jacobian(dx * mid, dy * mid).min() >= floor else (lo, mid)
    return lo


def warp(a, dx, dy):
    n = a.shape[0]
    y, x = np.mgrid[0:n, 0:n].astype(float)
    return map_coordinates(a, [y - dy, x - dx], order=1, mode='grid-wrap')


def chop(H, strength):
    """Gerstner 式的水平位移：波峰變尖、波谷變寬。回傳位移場與變形後的高度。"""
    dx, dy = displacement(H)
    dx, dy = dx * strength, dy * strength
    return dx, dy, warp(field(H), dx, dy)


def slope(h):
    hx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2
    hy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / 2
    return hx, hy


def save_gray(name, a, quality=82):
    Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)).save(
        OUT / f'{name}.webp', quality=quality, method=6)


# 每張紋理只放一個窄波帶（波長相差約 3.5 倍）。短波交給貼得更密的層，
# 它們在 CSS 裡各自依色散關係移動，小漣漪才不會黏在長浪上一起滑。
BAND = dict(lo=3, hi=11)
# 主湧浪：白沫要用同一個波，才會落在畫面上看得到的浪頭上。波峰拉尖、波谷放寬，上限是波面不折疊
SWELL = dict(seed=11, heading=0, sharp=11)


def swell_spectrum():
    return spectrum(SWELL['seed'], SWELL['heading'], spread=4, **BAND)


def wave(name, seed, heading, sharp=4.5):
    """面向鏡頭的斜面看進深水偏暗，背向鏡頭的斜面反射低空偏亮：灰階就是沿視線的斜率。"""
    H = spectrum(seed, heading, spread=4, **BAND)
    sharp = sharpness(H, sharp)
    _, _, h = chop(H, strength=sharp)
    hx, hy = slope(h)
    shade = hy + .25 * hx
    save_gray(name, .5 + shade / shade.std() * .17)


def foam():
    """白沫長在 wave-a 自己的波峰上：用同一個波譜算波面最擠的地方，跟著 wave-a 一起移動。

    這裡只留浪頭和很短的後緣。浪頭過後留下的泡沫紋路移動得比波慢得多，
    另外放在 foam-residue.webp，不能烘在這張跟著波走的紋理裡。
    """
    H = swell_spectrum()
    dx, dy = displacement(H)
    strength = sharpness(H, SWELL['sharp'])
    dx, dy = dx * strength, dy * strength
    jac = jacobian(dx, dy)
    edge = np.percentile(jac, 6)
    crest = smoothstep(edge + .12, edge - .1, jac)
    broken = field(spectrum(73, 0, spread=0, lo=8, hi=70, power=1.3))
    crest = crest * smoothstep(-.7, .9, broken / broken.std())

    # 波往 +y 走，後緣在波峰後方（-y），只拖很短一段
    kernel = np.zeros((N, N))
    kernel[-np.arange(28), 0] = np.exp(-np.arange(28) / 9.)
    trail = np.fft.ifft2(np.fft.fft2(crest) * np.fft.fft2(kernel / kernel.sum())).real
    trail = gaussian_filter(trail, (1.5, 4), mode='wrap')

    # 密度決定門檻：浪頭是整片白沫，後緣碎成網狀；邊緣留 2–3 像素的衰減，不像剪紙
    lace = field(spectrum(72, 0, spread=0, lo=16, hi=240, power=1.5))
    lace = 1 - np.abs(lace) / lace.std() / 2
    density = np.clip(gaussian_filter(crest, 1, mode='wrap') * 1.25 + trail * 2.2, 0, 1.15)
    foam = smoothstep(.98 - density, 1.42 - density, lace) * smoothstep(.02, .25, density)
    foam = gaussian_filter(foam, 1.2, mode='wrap')

    # 位移是在原本的座標算的，搬到 wave-a 變形後的位置，白沫才會落在看得到的浪頭上
    foam = warp(foam, dx, dy)
    save_gray('foam', foam)

    # 遠處的白沫不走濾鏡：斑塊先烘進透明度，CSS 只要平移一張圖。
    # 遠段一列有幾十格並排，長浪峰上的白沫會連成一條橫線，所以只留零星的短片段
    gate = field(spectrum(74, 0, spread=0, lo=3, hi=10, power=1.5))
    alpha = foam * smoothstep(.9, 1.8, gate / gate.std())
    Image.fromarray((np.dstack([np.ones((N, N, 3)), alpha]) * 255 + .5).astype(np.uint8)).save(
        OUT / 'foam-far.webp', quality=70, alpha_quality=70, method=6)


def foam_gate():
    """碎浪的閘門：約 10vh 的亮斑以群速度（波速的一半）前進，浪頭從後面追上、穿過時才碎。"""
    a = field(spectrum(75, 0, spread=0, lo=2, hi=5, power=1.5, n=128))
    save_gray('foam-gate', smoothstep(-.2, 1.7, a / a.std()), quality=70)


def save_rgba(name, rgb, alpha, quality=72):
    rgba = np.dstack([np.broadcast_to(rgb, alpha.shape + (3,)), alpha])
    Image.fromarray((np.clip(rgba, 0, 1) * 255 + .5).astype(np.uint8)).save(
        OUT / f'{name}.webp', quality=quality, alpha_quality=quality, method=6)


def calm():
    """平靜區：用接近中灰的半透明層壓住波浪的對比，等於局部降低振幅。

    掠射角下平滑的水面反射較多天空，所以灰階略高於 0.5，遠處又比近處更亮一點。
    """
    a = field(spectrum(76, 0, spread=0, lo=1, hi=4, power=1.5, n=256))
    alpha = smoothstep(.1, 1.5, a / a.std()) * .85
    save_rgba('calm', np.full(3, 134 / 255), alpha)
    save_rgba('calm-far', np.full(3, 140 / 255), alpha)


def foam_residue():
    """浪頭碎過以後留下的泡沫：一片片斑駁、有破洞的薄泡沫，沿風向（+y）略微拉長，外圈是偏青綠的曝氣水。

    從低角度看，透視會把 y 方向壓扁好幾倍，細線會變成像字一樣的捲曲線條，所以這裡用片狀的泡沫，不用細線。
    """
    patches = field(spectrum(78, 0, spread=0, lo=2, hi=7, power=1.2))
    patches = smoothstep(1.3, 2.6, patches / patches.std())
    kx, ky, _ = modes()
    k = np.hypot(kx, ky * 2.5)
    k = np.where(k == 0, 1, k)
    rng = np.random.default_rng(77)
    band = smoothstep(14, 24, k) * (1 - smoothstep(120, 200, k))
    holes = field((rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))) * band * k ** -1.4)
    holes = smoothstep(-.3, .9, holes / holes.std())
    core = gaussian_filter(patches * holes, 1, mode='wrap') * .34
    glow = gaussian_filter(patches, 6, mode='wrap') * .16
    alpha = core + glow * (1 - core)
    white = np.array([.9, .94, .96])
    teal = np.array([.12, .62, .58])
    rgb = (white * core[..., None] + teal * (glow * (1 - core))[..., None]) / np.maximum(alpha, 1e-4)[..., None]
    save_rgba('foam-residue', rgb, alpha)


def patch():
    """大尺度的斑塊：讓浪花在不同地方生滅，而不是整片同時出現。"""
    a = field(spectrum(81, 0, spread=0, lo=1, hi=6, power=1.5, n=256))
    save_gray('patch', smoothstep(.2, 1.5, a / a.std()), quality=70)


def glint():
    """太陽的鏡面反射：只有斜率剛好的小面才亮，所以是極小的亮點。"""
    H = spectrum(91, 0, spread=1, lo=10, hi=180, power=1.5)
    _, _, h = chop(H, strength=2.5)
    hx, hy = slope(h)
    hx, hy = hx / hx.std(), hy / hy.std()
    spark = np.exp(-((hy - 1.5) ** 2 + (hx * .7) ** 2) / (2 * .36 ** 2))
    save_gray('glint', spark ** 1.1, quality=80)


def volume(n, beta, seed):
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(n, 1 / n)
    fx, fy, fz = np.meshgrid(f, f, f, indexing='ij')
    k = np.sqrt(fx ** 2 + fy ** 2 + fz ** 2)
    k[0, 0, 0] = 1
    a = np.fft.ifftn(np.fft.fftn(rng.normal(size=(n, n, n))) * k ** (-beta / 2)).real
    return a / a.std()


def clouds():
    """體積雲：對雲層光線步進，往太陽再走幾步算自陰影，遠處融進大氣。"""
    width, height = 2600, 460
    focal, span_x, span_y = 200, 115.5, 40
    u = (np.arange(width) + .5) / width * 2 - 1
    v = 1 - (np.arange(height) + .5) / height
    ux, vy = np.meshgrid(u * span_x, v * span_y)
    d = np.stack([ux, np.full_like(ux, focal), vy + .35], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)

    n = 160
    shape = volume(n, 3.1, 5)
    detail = volume(n, 2.2, 6)
    period = 34.
    base, top = 2.6, 3.9

    def density(p):
        c = p / period * n
        sample = lambda vol: map_coordinates(vol, c.T, order=1, mode='grid-wrap')
        rel = (p[:, 2] - base) / (top - base)
        profile = smoothstep(0, .1, rel) * (1 - smoothstep(.45, 1, rel))
        value = sample(shape) * .82 + (1 - np.abs(sample(detail))) * .34 - .34
        return smoothstep(.66, 1.2, value * (.35 + .65 * profile) + (profile - 1) * .55)

    sun = np.array([-.45, .35, .82])
    sun /= np.linalg.norm(sun)
    sun_color = np.array([1.12, 1.08, 1.0])
    shade_low = np.array([.56, .64, .76])
    shade_high = np.array([.82, .88, .95])
    haze = np.array([.80, .885, .95])

    t0 = base / np.maximum(d[..., 2], 1e-3)
    t1 = np.minimum(top / np.maximum(d[..., 2], 1e-3), 120.)
    t0 = np.minimum(t0, 120.)
    steps = 96
    dt = (t1 - t0) / steps
    sigma = 6.5
    jitter = np.random.default_rng(7).random((height, width))  # 抖動起點，消除步進條紋

    transmit = np.ones((height, width))
    light = np.zeros((height, width, 3))
    distance = np.zeros((height, width))
    for i in range(steps):
        active = (transmit > .012) & (dt > 0)
        if not active.any():
            break
        t = t0[active] + (i + jitter[active]) * dt[active]
        p = d[active] * t[:, None]
        rho = density(p)
        hit = rho > .004
        if not hit.any():
            continue
        tau = np.zeros(hit.sum())
        q = p[hit]
        for j in range(1, 6):
            tau += density(q + sun * j * .16) * .16 * sigma
        rel = np.clip((q[:, 2] - base) / (top - base), 0, 1)[:, None]
        direct = np.exp(-tau)[:, None] * .62 + np.exp(-tau * .22)[:, None] * .38
        ambient = shade_low * (1 - rel) + shade_high * rel
        color = sun_color * direct * .86 + ambient * .78
        step = 1 - np.exp(-rho[hit] * sigma * dt[active][hit])
        gain = transmit[active][hit] * step

        index = np.flatnonzero(active.ravel())[hit]
        light.reshape(-1, 3)[index] += color * gain[:, None]
        distance.ravel()[index] += t[hit] * gain
        transmit.ravel()[index] *= 1 - step

    alpha = 1 - transmit
    safe = np.maximum(alpha, 1e-4)
    color = light / safe[..., None]
    far = np.clip(distance / safe / 110, 0, 1)[..., None]
    color = color * (1 - far ** 1.3) + haze * far ** 1.3
    alpha = alpha * (1 - far[..., 0] ** 2.4 * .75)
    rgba = np.dstack([np.clip(color, 0, 1), alpha])
    rgba = gaussian_filter(rgba, (.9, .9, 0))
    Image.fromarray((rgba * 255 + .5).astype(np.uint8)).save(
        OUT / 'clouds.webp', quality=88, alpha_quality=90, method=6)


JOBS = {
    # 方向是 CSS 位移向量的角度：(0,1)、(1,2)、(-1,2)、(1,1)、(-1,3)，循環才能剛好接回
    'wave-a': lambda: wave('wave-a', SWELL['seed'], SWELL['heading'], sharp=SWELL['sharp']),
    'wave-b': lambda: wave('wave-b', 12, 26.57, sharp=9),
    'wave-c': lambda: wave('wave-c', 13, -26.57),
    'wave-d': lambda: wave('wave-d', 14, 45, sharp=3),
    'wave-e': lambda: wave('wave-e', 15, -18.43, sharp=3),
    'foam': foam,
    'foam-gate': foam_gate,
    'foam-residue': foam_residue,
    'calm': calm,
    'patch': patch,
    'glint': glint,
    'clouds': clouds,
}

if __name__ == '__main__':
    for name in sys.argv[1:] or JOBS:
        JOBS[name]()
        out = OUT / f'{name}.webp'
        print(name, f'{out.stat().st_size // 1024} KB' if out.exists() else '')
