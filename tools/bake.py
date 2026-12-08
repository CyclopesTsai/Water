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
# 太陽：仰角、方位角（度，0 為正前方，負值偏左）
SUN = dict(elevation=20, azimuth=-12)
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


def glitter():
    """太陽倒影裡的閃點：要夠密、每點夠大，海面平面以低解析度光柵化時才不會被平均掉。"""
    n = 512
    H = spectrum(92, 0, spread=1, lo=12, hi=110, power=1.5, n=n)
    _, _, h = chop(H, strength=1.5)
    hx, hy = slope(h)
    hx, hy = hx / hx.std(), hy / hy.std()
    spark = np.exp(-((hy - .6) ** 2 + (hx * .8) ** 2) / (2 * .3 ** 2))
    spark = gaussian_filter(spark, .6, mode='wrap')
    save_gray('glitter', np.clip(spark / np.percentile(spark, 99.7), 0, 1) ** 1.4, quality=85)


def volume(n, beta, seed):
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(n, 1 / n)
    fx, fy, fz = np.meshgrid(f, f, f, indexing='ij')
    k = np.sqrt(fx ** 2 + fy ** 2 + fz ** 2)
    k[0, 0, 0] = 1
    a = np.fft.ifftn(np.fft.fftn(rng.normal(size=(n, n, n))) * k ** (-beta / 2)).real
    return a / a.std()


# 雲的長度單位約 400 m：凝結高度（雲底）約 1 km，地球半徑 6371 km。
# 視線越平，碰到雲層的距離越遠，最遠的雲因為地球曲率沉到海平線上
CLOUD = dict(base=2.6, earth=15900.)
# 遠中近三層各烘一張，CSS 讓近的飄得快、遠的飄得慢，才有視差：
# (名稱, 雲心的距離範圍, 體素格距, 補空的覆蓋率, 補空雲的最小與最大半徑)。
# 主要的雲照 CLOUD_LAYOUT 的構圖擺；其餘的空隙再隨機撒些小雲與碎雲，大小差十倍以上
CLOUD_LAYERS = (
    ('near', 14, 32, .06, .02, .2, 1.1),
    ('mid', 32, 84, .09, .03, .22, 1.4),
    ('far', 84, 340, .22, .07, .3, 2.4),
)
# 構圖：(朵數, 雲底在畫面上的位置, 寬, 高寬比, 垂直壓扁)，單位是 720 px 高畫面上的 px（天空高 244.8 px）。
# 近處兩三朵大雲從頭頂延伸出畫面，中景幾朵成片，海平線上方一排漸遠的雲。
# 雲底都在同一個凝結高度，所以畫面上雲底越低就越遠，寬高再依透視放大成實際尺寸
CLOUD_LAYOUT = {
    'far': (22, (208, 238), (40, 150), (.40, .60), .6),
    'mid': (6, (150, 200), (80, 240), (.45, .62), .75),
    'near': (3, (55, 100), (280, 420), (.42, .55), 1.),
}


def worley(n, cells, seed):
    """無縫的 3D Worley F1（以格為單位的距離）：F1 小的地方是一顆顆圓頂，大的地方是圓頂之間的皺褶。"""
    rng = np.random.default_rng(seed)
    pts = rng.random((cells, cells, cells, 3))
    g = (np.arange(n) + .5) / n * cells
    X, Y, Z = np.meshgrid(g, g, g, indexing='ij')
    cx, cy, cz = (np.floor(a).astype(int) for a in (X, Y, Z))
    best = np.full(X.shape, 9.)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            for oz in (-1, 0, 1):
                f = pts[(cx + ox) % cells, (cy + oy) % cells, (cz + oz) % cells]
                d2 = ((X - cx - ox - f[..., 0]) ** 2 + (Y - cy - oy - f[..., 1]) ** 2
                      + (Z - cz - oz - f[..., 2]) ** 2)
                np.minimum(best, d2, out=best)
    return np.sqrt(best).astype(np.float32)


def rotation(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q


_cloud_floor = gaussian_filter(np.random.default_rng(23).normal(size=(512, 512)), 6, mode='wrap')
_cloud_floor = (_cloud_floor / _cloud_floor.std()).astype(np.float32)


def cloud_floor(x, y):
    """凝結高度隨地點緩慢起伏約 ±20 m：同一層的雲底大致對齊，遠處一排排的雲底又不會連成同一條線。"""
    c = [np.atleast_1d(y) * 2., np.atleast_1d(x) * 2.]
    return CLOUD['base'] + .05 * map_coordinates(_cloud_floor, c, order=1, mode='grid-wrap')


def place_cumulus(rng, y0, y1, cover, rmin, rmax, avoid=(), front=()):
    """晴天積雲：大小呈長尾分布（碎雲很多、大雲很少），成群出現。

    每朵雲有自己的走向與長寬比、被風切吹歪的程度、雲底高低和密度。
    大雲旁邊常接著幾朵小一點的，連成一片；邊上再散著幾縷淡淡的碎雲。
    avoid 裡的雲（構圖擺好的）不會被蓋到；front 裡的雲在畫面上不會被擋在後面：
    小雲擋在大雲前面時亮度差太多，看起來像貼上去的。
    """
    def rect(c, grow=1.):
        """雲在畫面上大約佔的範圍（vh）：左右、雲底、雲頂。"""
        k = 200 / c['y']
        half = c['R'] * (.7 * c['sx'] + .25) * grow * k
        e0 = (CLOUD['base'] - c['y'] ** 2 / (2 * CLOUD['earth'])) * k
        return c['x'] * k - half, c['x'] * k + half, e0 - .3 * c['R'] * k, e0 + (c['H'] + .5 * c['R']) * k

    blocks = [(rect(c), c['y'] + c['R']) for c in front if c['kind'] == 'cumulus']

    def hidden(c):
        r = rect(c)
        return any(c['y'] < far and r[0] < b[1] and b[0] < r[1] and r[2] < b[3] and b[2] < r[3] for b, far in blocks)

    clump = gaussian_filter(rng.normal(size=(256, 256)), 5, mode='wrap')
    clump /= clump.std()
    wedge = lambda y: y * .62 + 4  # 視野左右 ±30°
    area = (wedge(y0) + wedge(y1)) * (y1 - y0)
    clouds, covered, tries = [], 0., 0

    def cloud(x, y, R, kind):
        if kind == 'scud':
            return dict(x=x, y=y, R=R, H=R * rng.uniform(.3, .55), sx=rng.uniform(1.4, 2.8),
                        angle=rng.uniform(0, np.pi), shear=0., lift=rng.uniform(.05, .3),
                        k=rng.uniform(.2, .5), kind=kind)
        H = R * rng.uniform(.5, 1.05) * (1 + .3 * smoothstep(1, .4, R))
        if rng.random() < .12:
            H *= 1.5  # 少數長得較高的中積雲
        return dict(x=x, y=y, R=R, H=min(H, 3.2), sx=rng.uniform(1., 2.2) ** (1 if R > .6 else .5),
                    angle=rng.uniform(0, np.pi), shear=rng.uniform(-.45, .45), lift=rng.uniform(-.03, .05),
                    k=rng.uniform(.8, 1.), kind=kind)

    while covered < cover * area and tries < 400000:
        tries += 1
        y = np.sqrt(rng.uniform(y0 ** 2, y1 ** 2))
        x = rng.uniform(-wedge(y), wedge(y))
        if rng.random() > smoothstep(-.6, 1.2, clump[int(x / 2) % 256, int(y / 2) % 256]):
            continue
        R = min(rmin * (1 - rng.random()) ** (-1 / 1.15), rmax)
        if any((x - c['x']) ** 2 + (y - c['y']) ** 2 < ((R + c['R'] * c.get('reach', 1)) * .8) ** 2
               for c in (*avoid, *clouds[-150:]) if c['kind'] == 'cumulus'):
            continue
        if hidden(dict(x=x, y=y, R=R, H=R * 1.2, sx=2.4)):
            continue
        kind = 'scud' if R < rmin * 2 and rng.random() < .5 else 'cumulus'
        group = [cloud(x, y, R, kind)]
        if kind == 'cumulus' and rng.random() < .4:
            # 連成一片：沿同一個走向接上一兩朵
            a = group[0]['angle']
            px, py, pr = x, y, R
            for _ in range(rng.integers(1, 4)):
                r = pr * rng.uniform(.4, .85)
                th = a + rng.normal(0, .35)
                gap = (pr + r) * rng.uniform(.55, .8) * rng.choice([-1, 1])
                px, py, pr = px + gap * np.cos(th), py + gap * np.sin(th), r
                group.append(cloud(px, py, r, 'cumulus'))
                group[-1]['lift'] = group[0]['lift'] + rng.normal(0, .04)
        if kind == 'cumulus' and R > .8 and rng.random() < .6:
            # 大雲邊上散著的碎雲
            for _ in range(rng.integers(1, 4)):
                th = rng.uniform(0, 2 * np.pi)
                rr = R * rng.uniform(1.1, 1.7)
                group.append(cloud(x + rr * np.cos(th), y + rr * np.sin(th), R * rng.uniform(.12, .3), 'scud'))
        group = [c for c in group if not hidden(c)]
        clouds += group
        covered += sum(np.pi * c['R'] ** 2 * c['sx'] * (1 if c['kind'] == 'cumulus' else .3) for c in group)
    return clouds


def compose_cumulus(rng):
    """照 CLOUD_LAYOUT 擺主要的雲，回傳 {層: [雲]}。

    畫面上的位置用 random.Random(7) 抽，順序與 SVG 版的產生器一樣，兩版的構圖才對得上。
    雲底在凝結高度上：由畫面上雲底的高度解出距離（含地球曲率），寬高照透視換成實際尺寸，
    再挑一組拉長比例與半徑，讓 cumulus_spheres 長出來的雲差不多這麼寬。
    雲沿著畫面橫向拉長，所以看起來寬而扁；高的那幾朵在近處，會從畫面上緣延伸出去。
    畫面上跟較大的雲疊在一起的，併到那朵雲的距離上連成一片、雲底對齊；
    不然小的那朵會跑到大雲前面，雲底比大雲高一截，亮度又不同，像貼上去的。
    """
    import random
    pick = random.Random(7)
    base, Re = CLOUD['base'], CLOUD['earth']

    def distance(e):
        b = (e + .35) / 200
        return (-b + np.sqrt(b * b + 2 * base / Re)) * Re  # y²/2Re + (e + .35)·y/200 = base

    out = {}
    for layer, (n, bys, ws, hws, squash) in CLOUD_LAYOUT.items():
        shots = []  # 畫面上（vh）：中心、雲底、寬、高
        for i in range(n):
            xf = (pick.uniform(-.08, 1.08) if layer != 'near'
                  else (.1, .52, .92)[i] + pick.uniform(-.05, .05))
            W = pick.uniform(*ws)
            H = W * pick.uniform(*hws) * squash
            by = pick.uniform(*bys)
            if layer == 'near':
                by = pick.uniform(*bys)
            for _ in range(pick.randint(2, 4) * 3):
                pick.random()  # SVG 版拿來擺雲塔，這裡由 cumulus_spheres 自己長
            shots.append(((xf - .5) * 1331 / 7.2, (244.8 - by) / 7.2, W / 7.2, H / 7.2))
        out[layer] = group = []
        placed = []
        for u, e, W, H in sorted(shots, key=lambda q: -q[2]):
            y = distance(e)
            for pu, pe, pW, pH, py, pR in placed:
                if abs(u - pu) < (W + pW) / 2 * .9 and e < pe + pH and pe < e + H:
                    y = py + pR * rng.uniform(.2, .6)
                    break
            Wu, Hu = W * y / 200, H * y / 200
            sx = rng.uniform(1.5, 2.2)
            R = Wu / (2 * (.7 * sx + .25)) * 1.3  # 輪廓被侵蝕後會比球團小一圈
            placed.append((u, e, W, H, y, R))
            group.append(dict(x=u * y / 200, y=y + R * .5, R=R, H=float(np.clip(Hu * 1.1, .45 * R, 4.)),
                              sx=sx, angle=rng.normal(0, .12), shear=rng.uniform(-.3, .3),
                              lift=rng.normal(0, .015), k=rng.uniform(.85, 1.), kind='cumulus', reach=sx * .8))
            if layer == 'near' and rng.random() < .6:
                # 近處大雲邊上散著的碎雲：跟大雲差不多遠、在半腰的高度，才不會像從雲底垂下來的水滴
                for _ in range(rng.integers(1, 4)):
                    side = rng.choice([-1, 1])
                    r = R * rng.uniform(.12, .3)
                    group.append(dict(x=u * y / 200 + side * R * (.7 * sx + .25) * rng.uniform(1.35, 1.9),
                                      y=y + rng.uniform(-.2, .3) * R, R=r,
                                      H=r * rng.uniform(.3, .55), sx=rng.uniform(1.4, 2.8),
                                      angle=rng.normal(0, .3), shear=0., lift=rng.uniform(.35, .9),
                                      k=rng.uniform(.2, .5), kind='scud'))
    return out


def cumulus_spheres(rng, c):
    """一朵雲是一團球，回傳 (x, y, z, 半徑, 這朵雲的雲底)。

    積雲：底下一層球被雲底切平；最高的塔不在正中間，上面的球往塔收成圓頂；
    整朵順著自己的走向拉長，上半部被風切往下風推歪；上半部的球再長出小球，是花椰菜的頂。
    中心補幾顆實心的球，不然陽光會從球之間的空隙漏進來。碎雲只是幾顆扁扁的球。
    """
    x, y, R, H, sx = c['x'], c['y'], c['R'], c['H'], c['sx']
    base = float(cloud_floor(x, y)[0]) + c['lift']
    ca, sa = np.cos(c['angle']), np.sin(c['angle'])
    out = []

    def put(a, b, z, r):
        out.append((x + a * ca - b * sa + c['shear'] * (z - base), y + a * sa + b * ca, z, r, base))

    def disk(ra, rb):
        while True:
            a, b = rng.uniform(-1, 1, 2)
            if a * a + b * b < 1:
                return a * ra, b * rb

    if c['kind'] == 'scud':
        for _ in range(2 + int(sx * 2)):
            a, b = disk(R * .8 * sx, R * .5)
            r = R * rng.uniform(.3, .55)
            put(a, b, base + H * rng.uniform(.2, .6), r)
        return [(*o[:4], base - 1.) for o in out]  # 碎雲沒有平的雲底
    # 小積雲壓扁、拉長，才不會像一顆顆圓圓的圖示。只改尺寸不改球數，亂數序列與構圖不變
    small = smoothstep(1.3, .4, R)
    H *= 1 - .35 * small
    w = sx * (1 + .8 * small)
    for _ in range(3 + int(R * 2 * sx)):
        a, b = disk(R * .7 * w, R * .55)
        r = R * rng.uniform(.3, .5)
        put(a, b, base + r * rng.uniform(-.15, .3), r)
    ta, tb = rng.uniform(-.4, .4) * R * w, rng.uniform(-.25, .25) * R
    body = []
    for _ in range(3 + int(R * 3 * np.sqrt(sx))):
        rel = rng.random() ** .85
        spread = R * .62 * (1 - rel) ** 1.1 + R * .06  # 越往上越往塔收，輪廓才是圓頂
        a, b = disk(spread * w * (1 - .4 * rel), spread)
        r = R * rng.uniform(.3, .45) * (1 - .3 * rel)
        body.append((ta * rel + a, tb * rel + b, base + rel * (H - r) + r * .3, r))
    for rel in (.15, .4, .65):
        put(ta * rel, tb * rel, base + rel * H * .9, R * .5 * (1 - .45 * rel))
    for side in (-1, 1):
        put(side * R * .45 * (w - 1), 0, base + H * .25, R * .45)
    for a, b, z, r in body:
        put(a, b, z, r)
        n = rng.normal(size=3)
        n[2] = abs(n[2]) + .8
        n /= np.linalg.norm(n)
        put(a + n[0] * r * .8, b + n[1] * r * .8, z + n[2] * r * .8, r * rng.uniform(.45, .65))
    return out


def cumulus_sdf(rng, clouds, y0, y1, h):
    """把所有球畫進體素格，值是到最近球面的近似距離（雲裡為正），雲底用各朵雲自己的高度切平。
    另一個粗兩倍的格子記下每處屬於哪種雲：大小（邊緣要多軟）與密度（碎雲很淡）。
    再算每一直行到最近的雲有多遠，光線步進可以一口氣跳過空的天空。"""
    from scipy.ndimage import distance_transform_edt
    base = CLOUD['base']
    balls = [(c, cumulus_spheres(rng, c)) for c in clouds]
    rmax = max(c['R'] * c['sx'] for c in clouds)
    xm = max(y1 * .62 + 4, max(abs(b[0]) + b[3] for _, bs in balls for b in bs) + 1)
    ya, yb = max(y0 - rmax * 2, 1), y1 + rmax * 2
    za, zb = base - .6, max(b[2] + b[3] for _, bs in balls for b in bs) + .6
    shape = lambda g: tuple(int((b - a) / g) + 2 for a, b in ((za, zb), (ya, yb), (-xm, xm)))
    F = np.full(shape(h), -h * 3, np.float32)
    K = np.zeros(shape(2 * h), np.float32)
    S = np.ones(shape(2 * h), np.float32)

    def box(g, cx, cy, cz, r, dims):
        lo = [max(int((v - r - o) / g), 0) for v, o in ((cz, za), (cy, ya), (cx, -xm))]
        hi = [min(int((v + r - o) / g) + 2, m) for (v, o), m in zip(((cz, za), (cy, ya), (cx, -xm)), dims)]
        if any(a >= b for a, b in zip(lo, hi)):
            return None
        zz = za + np.arange(lo[0], hi[0])[:, None, None] * g
        yy = ya + np.arange(lo[1], hi[1])[None, :, None] * g
        xx = -xm + np.arange(lo[2], hi[2])[None, None, :] * g
        return np.s_[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], xx, yy, zz

    for c, bs in balls:
        for cx, cy, cz, r, floor in bs:
            b = box(h, cx, cy, cz, r, F.shape)
            if b:
                sl, xx, yy, zz = b
                v = np.minimum(r - np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2), (zz - floor) * .7)
                np.maximum(F[sl], v, out=F[sl])
            b = box(2 * h, cx, cy, cz, r + 2 * h, K.shape)
            if b:
                sl, xx, yy, zz = b
                mine = (xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2 < (r + 2 * h) ** 2
                # 重疊的地方取較濃、較大的那朵
                K[sl] = np.where(mine, np.maximum(K[sl], c['k']), K[sl])
                S[sl] = np.where(mine & (c['k'] >= K[sl]), np.maximum(S[sl], c['R']), S[sl])
    empty = (distance_transform_edt(F.max(0) <= -h) * h).astype(np.float32)
    return dict(F=F, K=K, S=S, empty=empty, xm=xm, ya=ya, yb=ya + F.shape[1] * h, za=za, zb=za + F.shape[0] * h, h=h)


def sky_color(x, e):
    """style.css 裡 .sky 的顏色（漸層加太陽光暈）。x 是離畫面中線的距離、e 是海平線上的高度，單位都是 vh。"""
    stops = [(0, (0x2a, 0x7a, 0xd3)), (.38, (0x3a, 0x8b, 0xdc)), (.7, (0x6e, 0xaf, 0xe5)),
             (.9, (0xb5, 0xda, 0xf2)), (1, (0xe3, 0xf0, 0xf8))]
    s = np.clip(1 - e / 34, 0, 1)
    sky = np.stack([np.interp(s, [a for a, _ in stops], [c[k] for _, c in stops]) for k in range(3)], -1) / 255
    glow = np.interp(np.hypot(x + 42.5, e - 72.8), [0, 32, 78], [.6, .26, 0])[..., None]
    return sky * (1 - glow) + np.array([255, 248, 232]) / 255 * glow


def clouds(width=3600):
    """晴天積雲，分遠中近三層各做一次體積光線步進，各存一張圖。

    形狀：一團團的球決定大輪廓，邊緣是一段軟的密度斜坡，再用 Perlin-Worley 雜訊侵蝕：
    雜訊只吃掉密度低的邊緣，翻捲與薄霧都在邊上，雲心保持飽滿。
    光照只看大輪廓（不含侵蝕），明暗是大範圍的柔和漸層：
      - 往太陽取樣光學深度，幾個不同衰減係數的穿透量加權相加，近似多次散射；
      - powder：密度剛開始累積的外層吃不到四周散射過來的光，比裡面暗一點；
      - 天空光分方向：上方的藍天照亮雲頂與側面，雲底只吃到海面反射的藍灰。
    太陽在前方，看得到的多半是背光面；相位函數的窄波瓣讓太陽附近的雲邊發亮（雲滴的繞射）。
    遠處依距離融進同一方向的天空色（大氣透視）。
    """
    height = round(width * 40 / 231)
    focal, span_x, span_y = 200, 115.5, 40
    u = (np.arange(width) + .5) / width * 2 - 1
    v = 1 - (np.arange(height) + .5) / height
    ux, vy = np.meshgrid(u * span_x, v * span_y)
    d = np.stack([ux, np.full_like(ux, focal), vy + .35], -1).reshape(-1, 3)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    horizon = sky_color(ux, vy).reshape(-1, 3)
    base, Re = CLOUD['base'], CLOUD['earth']

    # 太陽在前方偏左、畫面上緣之外：逆光。style.css 的天空光暈與海上光帶用同一個位置
    elevation, azimuth = np.radians(SUN['elevation']), np.radians(SUN['azimuth'])
    sun = np.array([np.cos(elevation) * np.sin(azimuth), np.cos(elevation) * np.cos(azimuth), np.sin(elevation)])

    billow = worley(128, 8, 21)
    lump = volume(64, 3.2, 22).astype(np.float32)
    perlin = volume(64, 2.4, 24).astype(np.float32)
    rots = [rotation(s) for s in (31, 32, 33, 34, 35, 36)]

    def noise(vol, p, period, rot):
        return map_coordinates(vol, ((p @ rot.T) / period * vol.shape[0]).T, order=1, mode='grid-wrap')

    def density(f, p, detail=True):
        """回傳密度、海拔、侵蝕前的輪廓。detail=False 不做侵蝕，給光照用。"""
        z = p[:, 2] + (p[:, 0] ** 2 + p[:, 1] ** 2) / (2 * Re)  # 地球曲率
        h = f['h']
        c = [(z - f['za']) / h, (p[:, 1] - f['ya']) / h, (p[:, 0] + f['xm']) / h]
        D = map_coordinates(f['F'], c, order=1, mode='nearest')
        c = [a / 2 for a in c]
        K = map_coordinates(f['K'], c, order=1, mode='nearest')
        S = np.clip(map_coordinates(f['S'], c, order=1, mode='nearest'), .2, 2.5)
        # 大尺度的扭曲讓輪廓不對稱；雲底附近扭得少，同一層的雲底才是平的。
        # 邊緣是一段跟雲的大小成比例的軟斜坡
        floor = cloud_floor(p[:, 0], p[:, 1])
        twist = .3 + .7 * smoothstep(0, .6, z - floor)
        D = D + twist * (.1 * S / 1.5 * noise(lump, p, 6., rots[0]) + .04 * noise(lump, p, 1.2, rots[4]))
        soft = .08 + .13 * S
        shape = smoothstep(-.2 * soft, soft, D)
        dens = shape
        if detail:
            # Perlin-Worley：三層 Worley 圓頂加一點 Perlin，數值高的地方是翻捲的團塊
            pw = .5 * (1 - np.minimum(noise(billow, p, 3.2, rots[1]), 1) ** 2)
            pw += .3 * (1 - np.minimum(noise(billow, p, 1.2, rots[2]), 1) ** 2)
            pw += .2 * (1 - np.minimum(noise(billow, p, .45, rots[3]), 1) ** 2)
            pw = np.clip(pw + .18 * noise(perlin, p, 1.6, rots[5]), 0, 1)
            # 只侵蝕邊緣：輪廓值接近 1 的雲心不受影響，越靠外被吃得越多，剩下一縷縷半透明的薄霧
            ero = (1 - pw) * .8
            dens = np.clip((shape - ero) / (1 - ero), 0, 1)
        # 上升氣流絕熱冷卻，含水量隨高度增加：雲底較稀
        wet = .55 + .45 * smoothstep(0, .5, z - floor)
        return dens * K * wet, z, shape

    sigma, sigma_light = 24., 11.
    hg = lambda g, c: (1 - g * g) / (1 + g * g - 2 * g * c) ** 1.5
    cos = d @ sun
    # 跟太陽的角距：越靠近太陽，看到的越是穿透整朵雲的光，厚的雲身變灰、薄的雲邊發亮；
    # 離太陽越遠，看到的越是被照亮的側面，整朵偏白
    near_sun = np.exp(-np.degrees(np.arccos(np.clip(cos, -1, 1))) / 18)
    sun_color = np.array([1.0, .95, .86])
    sky_top = np.array([.70, .82, 1.])
    sky_side = np.array([.74, .84, .98])
    sea_light = np.array([.30, .40, .53])
    light_steps = np.array([.03, .06, .1, .16, .26, .42, .7, 1.2])
    up_steps = np.array([.06, .14, .3, .5])
    dxy = np.hypot(d[:, 0], d[:, 1])
    dz = d[:, 2]
    jitter = np.random.default_rng(7)  # 抖動步進的相位，消除條紋

    rng = np.random.default_rng(41)
    layout = compose_cumulus(rng)
    composed = [c for cl in layout.values() for c in cl]
    for name, y0, y1, h, cover, rmin, rmax in CLOUD_LAYERS:
        main = layout[name]
        fill = place_cumulus(rng, y0, y1, cover, rmin, rmax, avoid=main, front=composed)
        f = cumulus_sdf(rng, main + fill, y0, y1, h)
        # 射線在地球曲率下碰到雲層底、穿出雲層頂的距離
        t = Re * (-dz + np.sqrt(dz * dz + 2 * (base - .55) / Re))
        t = np.maximum(t, f['ya'] / d[:, 1])
        t_out = Re * (-dz + np.sqrt(dz * dz + 2 * f['zb'] / Re))
        t_out = np.minimum(t_out, f['yb'] / d[:, 1])
        transmit = np.ones(len(d))
        light = np.zeros((len(d), 3))
        dist = np.zeros(len(d))
        idx = np.flatnonzero(t < t_out)
        was_inside = np.zeros(len(d), bool)
        while idx.size:
            p = d[idx] * t[idx, None]
            empty = map_coordinates(f['empty'], [(p[:, 1] - f['ya']) / h, (p[:, 0] + f['xm']) / h],
                                    order=1, mode='nearest')
            fine = np.clip(.0008 * t[idx], .006, .45)  # 步長太粗，雲身會有一粒粒的深色雜點
            # 雜訊與軟邊會把雲面往外推，留餘量，雲邊才不會被切成直線
            inside = empty <= 1.5 * h + .4
            step = np.where(inside, fine, np.maximum((empty - h - .4) / dxy[idx], fine))
            # 每次從空的天空進到雲旁邊，第一步都抖動，不然相鄰像素的取樣點排成一樣的間距，雲身上會有橫紋
            entering = inside & ~was_inside[idx]
            step[entering] *= jitter.random(entering.sum())
            was_inside[idx] = inside
            if inside.any():
                j, q = idx[inside], p[inside]
                rho, z, shape = density(f, q)
                hit = rho > .002
                j, q, rho, z, shape, ds = j[hit], q[hit], rho[hit], z[hit], shape[hit], step[inside][hit]
                tau = np.zeros(len(j))
                s0 = 0.
                for s in light_steps:
                    tau += density(f, q + sun * (s0 + s / 2), detail=False)[0] * s * sigma_light
                    s0 += s
                # 天空光：往上、往鏡頭這側各走幾步，看被自己擋掉多少
                back = np.array([0, 0, .5]) - d[j]
                back /= np.linalg.norm(back, axis=-1, keepdims=True)
                seen = []
                for ray in (np.array([0, 0, 1.]), back):
                    s0, o = 0., 0.
                    for s in up_steps:
                        o = o + density(f, q + ray * (s0 + s / 2), detail=False)[0] * s
                        s0 += s
                    seen.append(np.exp(-o * 2.)[:, None])
                c = cos[j]
                # 多次散射：幾個衰減係數越來越小、相位越來越平的穿透量加權相加，雲心不會死灰
                ms = sum(.55 ** i * np.exp(-.4 ** i * tau) * (.3 * hg(.9 * .55 ** i, c) + .7 * hg(.3 * .55 ** i, c))
                         for i in range(4))
                narrow = .3 * hg(.9, c) * np.exp(-tau)  # 只有太陽附近才有的繞射亮邊
                glow = np.exp(-tau * (.06 + .1 * near_sun[j]))
                # powder：外層密度還低、吃不到四周散射過來的光，比裡面暗
                powder = .5 + .5 * (1 - np.exp(-4 * shape))
                sunlit = (.5 * (narrow + (ms - narrow) * powder) + .85 * glow * powder)[:, None]
                low = np.clip(z - cloud_floor(q[:, 0], q[:, 1]), 0, None)[:, None]
                underside = 1 - smoothstep(0, .7, low)
                # 雲底附近就算上方沒被擋，看到的天空也被雲身遮掉一大半
                ambient = (sky_top * (.3 + .45 * seen[0]) * (.55 + .45 * smoothstep(0, 1.2, low)) + sky_side * (.12 + .45 * seen[1]) * (.85 + .15 * powder[:, None])
                           + sea_light * .5 * underside)
                color = sun_color * sunlit + ambient
                a = 1 - np.exp(-rho * sigma * ds)
                gain = transmit[j] * a
                light[j] += color * gain[:, None]
                dist[j] += t[j] * gain
                transmit[j] *= 1 - a
            t[idx] += step
            idx = idx[(t[idx] < t_out[idx]) & (transmit[idx] > .01)]

        alpha = 1 - transmit
        safe = np.maximum(alpha, 1e-4)
        color = 1 - np.exp(-light / safe[:, None] * 1.9)
        # 大氣透視：顏色往同一方向的天空色靠，最遠的只剩跟 .sky 下緣同色的淡淡形狀；
        # 不透明度不變，前面的雲才不會透出後面的雲
        fog = (1 - np.exp(-(dist / safe / 200) ** 1.5))[:, None]
        color = color * (1 - fog) + horizon * fog
        # 預乘透明度再模糊，邊緣才不會混進透明像素的黑色
        pre = np.concatenate([np.clip(color, 0, 1) * alpha[:, None], alpha[:, None]], 1).reshape(height, width, 4)
        pre = gaussian_filter(pre, (.5, .5, 0))
        rgba = np.concatenate([pre[..., :3] / np.maximum(pre[..., 3:], 1e-4), pre[..., 3:]], -1)
        out = OUT / f'clouds-{name}.webp'
        Image.fromarray((np.clip(rgba, 0, 1) * 255 + .5).astype(np.uint8)).save(
            out, quality=90, alpha_quality=92, method=6)
        print(f'  {out.name}', f'{out.stat().st_size // 1024} KB')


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
    'glitter': glitter,
    'clouds': clouds,
}

if __name__ == '__main__':
    for name in sys.argv[1:] or JOBS:
        JOBS[name]()
        out = OUT / f'{name}.webp'
        print(name, f'{out.stat().st_size // 1024} KB' if out.exists() else '')
