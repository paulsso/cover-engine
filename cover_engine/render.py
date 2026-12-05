"""Oil-spill renderer: canvas score + analysis -> square cover.

Layers, bottom to top:
  1. black depths
  2. forms (formula curves), each at a depth: deeper = softer, dimmer, more broken up by
     oil, more refracted
  3. the oil surface: thickness shading, faint thin-film iridescence, specular glints

The identity lives here: the oil, the depth model and the colour mapping are fixed.
"""
from __future__ import annotations

import hashlib

import numpy as np
import skia
from PIL import Image, ImageFilter

from .attractors import SYSTEMS, best_fits, points_for
from .formulas import fourier, stem_color

MODES = ["line", "glow"]
FORMS = list(SYSTEMS) + ["sculpture"]


# --------------------------------------------------------------------------- helpers

def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def _paint(rgb, alpha=1.0, stroke: float | None = None) -> skia.Paint:
    p = skia.Paint()
    p.setAntiAlias(True)
    p.setColor4f(skia.Color4f(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, float(alpha)))
    if stroke is not None:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(float(stroke))
        p.setStrokeCap(skia.Paint.kRound_Cap)
        p.setStrokeJoin(skia.Paint.kRound_Join)
    return p


def _poly(pts, closed=False) -> skia.Path:
    path = skia.Path()
    path.moveTo(float(pts[0][0]), float(pts[0][1]))
    for q in pts[1:]:
        path.lineTo(float(q[0]), float(q[1]))
    if closed:
        path.close()
    return path


def _fbm(S, octaves, rng, base=3):
    """Smooth noise in [-1, 1]."""
    out = np.zeros((S, S), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        g = base * 2 ** o + 1
        small = rng.standard_normal((g, g)).astype(np.float32)
        out += amp * np.asarray(Image.fromarray(small).resize((S, S), Image.BICUBIC))
        tot += amp
        amp *= 0.55
    out /= tot
    return out / (np.abs(out).max() + 1e-9)


def _blur(arr, sigma):
    """Gaussian blur of an (S, S, C) float array in 0..255 via PIL (fast C)."""
    if sigma < 0.5:
        return arr
    chans = [np.asarray(Image.fromarray(np.clip(arr[..., c], 0, 255).astype(np.uint8))
                        .filter(ImageFilter.GaussianBlur(sigma)), np.float32)
             for c in range(arr.shape[-1])]
    return np.stack(chans, -1)


def _hsv2rgb(h, s, v):
    i = np.floor(h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], -1)


def _smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# --------------------------------------------------------------------------- oil

class Oil:
    """The spill: a marbled thickness field (domain-warped noise) that drives shading,
    iridescent banding, occlusion of the forms below, and refraction."""

    def __init__(self, S, rng):
        from scipy.ndimage import gaussian_filter, map_coordinates
        self.S = S
        L = max(256, S // 4)                                           # work at low res: oil is smooth
        P = int(L * 1.5)                                               # padded field, cropped later:
        c0 = (P - L) // 2                                              # no streaks at the edges
        def n(oct, base):
            return _fbm(P, oct, rng, base=base)
        yy, xx = np.mgrid[0:P, 0:P].astype(np.float32)
        w1x, w1y = n(3, 2) * L * 0.09, n(3, 2) * L * 0.09
        w2x = map_coordinates(n(4, 3), [yy + w1y, xx + w1x], order=1, mode="reflect") * L * 0.06
        w2y = map_coordinates(n(4, 3), [yy + w1y, xx + w1x], order=1, mode="reflect") * L * 0.06
        thick = map_coordinates(n(2, 2), [yy + w2y, xx + w2x], order=1, mode="reflect")
        thick = gaussian_filter(thick, L / 70)[c0:c0 + L, c0:c0 + L]
        thick = (thick - thick.min()) / (np.ptp(thick) + 1e-9)
        occl = (n(3, 2)[c0:c0 + L, c0:c0 + L] + 1) / 2
        patch = (n(3, 2)[c0:c0 + L, c0:c0 + L] + 1) / 2
        up = lambda a: np.asarray(Image.fromarray(a.astype(np.float32)).resize((S, S), Image.BICUBIC))
        self.thick, self.occl, self.patch = up(thick), up(occl), up(patch)
        gy, gx = np.gradient(thick)
        mag = np.percentile(np.hypot(gx, gy), 99) + 1e-9
        self.gx, self.gy = up(gx / mag), up(gy / mag)                  # ~[-1, 1] slopes

    def refract(self, pts, depth, amount=0.03):
        """Bend geometry as if seen through the oil: deeper forms bend more."""
        ij = np.clip(pts.astype(int), 0, self.S - 1)
        d = np.stack([self.gx[ij[:, 1], ij[:, 0]], self.gy[ij[:, 1], ij[:, 0]]], 1)
        return pts + d * (0.3 + depth) * amount * self.S

    def local_depth(self, depth):
        """Depth varies across a form with the slick: parts surface, parts sink."""
        return np.clip(depth + 0.85 * (self.occl - 0.5) + 0.3 * (self.thick - 0.5), 0, 1)

    def surface(self, img, sheen, light_deg):
        S = self.S
        img *= (0.72 + 0.28 * (1 - self.thick))[..., None]            # thick oil darkens
        # thin-film interference: hue bands follow the marbling, only in some patches
        k = 3.0 * self.thick
        hue = (k + 0.1) % 1.0
        fringe = np.abs(np.sin(np.pi * k)) ** 6                       # thin bright bands on contours
        film = _hsv2rgb(hue, 0.6, 1.0)
        mask = (_smoothstep(0.5, 0.9, self.patch) * sheen * (0.02 + 0.16 * fringe))[..., None]
        img = 255 - (255 - img) * (1 - film * mask)                    # screen blend
        # broad specular sheen where the slick slopes toward the light
        a = np.radians(light_deg)
        nrm = np.stack([-self.gx * 0.6, -self.gy * 0.6, np.ones_like(self.gx)], -1)
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        h = np.array([np.cos(a), np.sin(a), 1.6])
        h /= np.linalg.norm(h)
        spec = np.clip(nrm @ h, 0, 1) ** 12
        spec = np.clip((spec - 0.3) / 0.7, 0, 1)
        img += (spec * sheen * 32)[..., None] * np.array([0.95, 0.97, 1.0], np.float32)
        xs = np.linspace(-1, 1, S, dtype=np.float32)
        r2 = xs[None, :] ** 2 + xs[:, None] ** 2
        img *= (1 - 0.3 * np.clip(r2 / 2, 0, 1))[..., None]
        return img


# --------------------------------------------------------------------------- form + echoes

def _transform(p2, x, y, size, rot, S, scale=1.0, twist=0.0, ripple=0.0, k=0):
    """Place a unit-box curve on the canvas; echoes expand, twist and ripple outward."""
    q = p2 - (p2.max(0) + p2.min(0)) / 2
    q = q / (np.abs(q).max() + 1e-9)
    if ripple and k:
        th = np.arctan2(q[:, 1], q[:, 0])
        q = q * (1 + ripple * 0.05 * k * np.sin(5 * th + 1.3 * k))[:, None]
    r = np.radians(rot + twist * k)
    R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    return q @ R.T * (size * scale * S / 2) + np.array([x * S, y * S])


def _draw_curve(pts, rgb, width, alpha, S, chunk=700):
    """Draw a long trajectory in overlapping chunks so dense regions build up light."""
    info = skia.ImageInfo.Make(S, S, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType)
    surf = skia.Surface.MakeRaster(info)
    cv = surf.getCanvas()
    cv.clear(skia.Color4f(0, 0, 0, 0))
    paint = _paint(rgb, alpha, stroke=width)
    for i in range(0, len(pts) - 1, chunk):
        cv.drawPath(_poly(pts[i:i + chunk + 1]), paint)
    return surf.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType,
                                            alphaType=skia.kPremul_AlphaType).astype(np.float32)


def _submerge(layer, depth, oil, S):
    """Parts of a form surface, parts sink: mix sharp and deep-blurred copies by local depth."""
    w = oil.local_depth(depth)[..., None]
    sharp = _blur(layer, 0.0006 * S)
    deep = _blur(layer, (0.004 + 0.012 * depth) * S)
    out = sharp * (1 - w) + deep * w
    return out * 0.9 * (1 - 0.85 * w) * np.clip(1.3 - 1.2 * w, 0, 1)


def form_points(form: dict, analysis: dict, cache) -> tuple[np.ndarray, dict]:
    """3D points of the foreground form + a description of its equation."""
    stem = analysis["stems"][form["stem"]]
    if form.get("system") in SYSTEMS:
        fit = next((f for f in best_fits(analysis, cache, form["stem"]) if f["system"] == form["system"]), None)
        if fit is not None:
            pts = points_for(fit)
            return pts[:, :2], fit
    f = fourier(form["stem"], stem, 12)
    return f.points, {"system": "sculpture", "equation": f.equation, "derivation": f.derivation}


def render(score: dict, analysis: dict, cache, S: int = 3000, with_form: bool = False):
    seed = _seed(analysis["slug"])                      # same track -> same oil
    rng = np.random.default_rng(seed)
    oil = Oil(S, rng)
    img = np.broadcast_to(np.array([6, 6, 8], np.float32), (S, S, 3)).copy()
    img *= (0.9 + 0.2 * oil.thick)[..., None]

    form, echo = score["form"], score.get("echo", {})
    stem = analysis["stems"][form["stem"]]
    p2, info = form_points(form, analysis, cache)
    rgb = stem_color(stem)
    x, y = float(np.clip(form["x"], 0, 1)), float(np.clip(form["y"], 0, 1))
    size = float(np.clip(form["size"], 0.1, 1.0))
    rot = float(form.get("rotation", 0))
    depth = float(np.clip(form.get("depth", 0.15), 0, 1))
    dense = info.get("system") in SYSTEMS
    width = float(np.clip(form.get("weight", 1.0), 0.2, 4)) * S * (0.0011 if dense else 0.003)
    alpha = 0.55 if dense else 1.0

    count = int(np.clip(echo.get("count", 0), 0, 10))
    spread = float(np.clip(echo.get("spread", 0.12), -0.3, 0.5))
    sink = float(np.clip(echo.get("sink", 0.12), 0, 0.4))
    decay = float(np.clip(echo.get("decay", 0.6), 0.1, 0.95))
    twist = float(echo.get("twist", 0))
    ripple = float(np.clip(echo.get("ripple", 0.3), 0, 1))

    form_img = np.zeros((S, S, 3), np.float32) if with_form else None
    for k in list(range(count, 0, -1)) + [0]:          # deepest echo first, the form last
        d_k = float(np.clip(depth + sink * k, 0, 1))
        src = p2 if k == 0 else p2[: max(400, int(len(p2) * 0.35 / k))]   # echoes thin out into rings
        pts = _transform(src, x, y, size, rot, S, 1 + spread * k, twist, ripple, k)
        pts = oil.refract(pts, d_k)
        layer = _draw_curve(pts, rgb, width * (1 - 0.06 * k), alpha, S)
        layer = _submerge(layer, d_k, oil, S) * (decay ** k)
        if form.get("mode") == "glow":
            img += _blur(layer, 0.012 * S)[..., :3] * 0.6
        a = layer[..., 3:4] / 255.0
        img = img * (1 - a) + layer[..., :3]
        if with_form:                                   # the lines alone, for the finishing pass
            form_img = form_img * (1 - a) + layer[..., :3]

    g = score.get("ground", {})
    img = oil.surface(img, float(np.clip(g.get("sheen", 0.4), 0, 1)), float(g.get("light_angle", 300)))
    img += rng.normal(0, 1.1, img.shape[:2]).astype(np.float32)[..., None]   # grain + anti-banding dither
    info = dict(info, stem=form["stem"], echo=dict(count=count, spread=spread, sink=sink,
                                                   decay=decay, twist=twist, ripple=ripple))
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
    return (out, info, form_img) if with_form else (out, info)


def formulas_markdown(info: dict, score: dict, analysis: dict) -> str:
    lines = [f"# {analysis['track']}", "", f"_{score.get('concept', '')}_", "",
             f"{analysis['tempo_bpm']} BPM · {analysis['key']}", "",
             f"## Form: the {info['stem']} stem as a {info['system']} {'attractor' if info['system'] != 'sculpture' else ''}", "",
             f"`{info['equation']}`", ""]
    if info.get("system") != "sculpture":
        lines += [f"The {info['stem']} loop, unfolded into 3D by delay embedding, matched to the "
                  f"{info['system']} system (shape similarity {info['similarity']:.2f}) and turned to the "
                  f"orientation that best fits it.", ""]
    else:
        lines += [info.get("derivation", ""), ""]
    e = info["echo"]
    if e["count"]:
        lines += ["## Echo", "", f"{e['count']} echoes, each {e['spread']:+.0%} larger, sinking "
                  f"{e['sink']:.2f} deeper, at {e['decay']:.0%} of the previous one's light.", ""]
    return "\n".join(lines)
