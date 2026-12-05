"""Fit a stem's sculpture to a strange attractor.

The delay-embedded loop is a reconstruction of the stem's dynamics. We find the classic
chaotic system (at a few parameter settings) and the 3D orientation whose silhouette best
matches the sculpture, by comparing blurred occupancy images over a grid of rotations.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from .formulas import project

SYSTEMS = {
    "Lorenz": dict(
        p={"σ": 10.0, "ρ": 28.0, "β": 8 / 3}, vary="ρ", dt=0.005, x0=(1.0, 1.0, 1.0),
        f=lambda X, p: np.stack([p["σ"] * (X[:, 1] - X[:, 0]),
                                 X[:, 0] * (p["ρ"] - X[:, 2]) - X[:, 1],
                                 X[:, 0] * X[:, 1] - p["β"] * X[:, 2]], 1),
        eq="dx/dt = {σ}(y − x),  dy/dt = x({ρ} − z) − y,  dz/dt = xy − {β}z"),
    "Rössler": dict(
        p={"a": 0.2, "b": 0.2, "c": 5.7}, vary="c", dt=0.02, x0=(1.0, 1.0, 0.0),
        f=lambda X, p: np.stack([-X[:, 1] - X[:, 2], X[:, 0] + p["a"] * X[:, 1],
                                 p["b"] + X[:, 2] * (X[:, 0] - p["c"])], 1),
        eq="dx/dt = −y − z,  dy/dt = x + {a}y,  dz/dt = {b} + z(x − {c})"),
    "Thomas": dict(
        p={"b": 0.208186}, vary="b", dt=0.05, x0=(1.1, 1.1, -0.01),
        f=lambda X, p: np.stack([np.sin(X[:, 1]) - p["b"] * X[:, 0],
                                 np.sin(X[:, 2]) - p["b"] * X[:, 1],
                                 np.sin(X[:, 0]) - p["b"] * X[:, 2]], 1),
        eq="dx/dt = sin y − {b}x,  dy/dt = sin z − {b}y,  dz/dt = sin x − {b}z"),
    "Aizawa": dict(
        p={"a": 0.95, "b": 0.7, "c": 0.6, "d": 3.5, "e": 0.25, "f": 0.1}, vary="a", dt=0.01,
        x0=(0.1, 0.0, 0.0),
        f=lambda X, p: np.stack([(X[:, 2] - p["b"]) * X[:, 0] - p["d"] * X[:, 1],
                                 p["d"] * X[:, 0] + (X[:, 2] - p["b"]) * X[:, 1],
                                 p["c"] + p["a"] * X[:, 2] - X[:, 2] ** 3 / 3
                                 - (X[:, 0] ** 2 + X[:, 1] ** 2) * (1 + p["e"] * X[:, 2])
                                 + p["f"] * X[:, 2] * X[:, 0] ** 3], 1),
        eq="dx/dt = (z − {b})x − {d}y,  dy/dt = {d}x + (z − {b})y,  "
           "dz/dt = {c} + {a}z − z³/3 − (x² + y²)(1 + {e}z) + {f}zx³"),
    "Halvorsen": dict(
        p={"a": 1.89}, vary="a", dt=0.005, x0=(-1.48, -1.51, 2.04),
        f=lambda X, p: np.stack([-p["a"] * X[:, 0] - 4 * X[:, 1] - 4 * X[:, 2] - X[:, 1] ** 2,
                                 -p["a"] * X[:, 1] - 4 * X[:, 2] - 4 * X[:, 0] - X[:, 2] ** 2,
                                 -p["a"] * X[:, 2] - 4 * X[:, 0] - 4 * X[:, 1] - X[:, 0] ** 2], 1),
        eq="dx/dt = −{a}x − 4y − 4z − y²,  dy/dt = −{a}y − 4z − 4x − z²,  dz/dt = −{a}z − 4x − 4y − x²"),
    "Chen": dict(
        p={"a": 35.0, "b": 3.0, "c": 28.0}, vary="c", dt=0.002, x0=(-0.1, 0.5, -0.6),
        f=lambda X, p: np.stack([p["a"] * (X[:, 1] - X[:, 0]),
                                 (p["c"] - p["a"]) * X[:, 0] - X[:, 0] * X[:, 2] + p["c"] * X[:, 1],
                                 X[:, 0] * X[:, 1] - p["b"] * X[:, 2]], 1),
        eq="dx/dt = {a}(y − x),  dy/dt = ({c} − {a})x − xz + {c}y,  dz/dt = xy − {b}z"),
    "Dadras": dict(
        p={"a": 3.0, "b": 2.7, "c": 1.7, "d": 2.0, "e": 9.0}, vary="c", dt=0.005, x0=(1.1, 2.1, -2.0),
        f=lambda X, p: np.stack([X[:, 1] - p["a"] * X[:, 0] + p["b"] * X[:, 1] * X[:, 2],
                                 p["c"] * X[:, 1] - X[:, 0] * X[:, 2] + X[:, 2],
                                 p["d"] * X[:, 0] * X[:, 1] - p["e"] * X[:, 2]], 1),
        eq="dx/dt = y − {a}x + {b}yz,  dy/dt = {c}y − xz + z,  dz/dt = {d}xy − {e}z"),
}
VARIATIONS = (0.92, 1.0, 1.08)
CACHE = Path(__file__).resolve().parent.parent / "work" / "_attractors.npz"
N_STEPS, TRANSIENT = 24000, 4000


@dataclass
class AttractorFit:
    system: str
    params: dict
    rotation: list          # 3x3, maps attractor space -> sculpture view space
    mirror: bool
    similarity: float
    equation: str
    points: np.ndarray      # (N, 3) rotated, normalised trajectory


def _integrate(spec, params_batch):
    """RK4, batched over parameter variants."""
    keys = list(spec["p"])
    P = {k: np.array([pb[k] for pb in params_batch]) for k in keys}
    X = np.tile(np.array(spec["x0"], float), (len(params_batch), 1))
    dt, out = spec["dt"], np.empty((N_STEPS, len(params_batch), 3))
    f = spec["f"]
    with np.errstate(all="ignore"):
        for i in range(TRANSIENT + N_STEPS):
            k1 = f(X, P); k2 = f(X + dt / 2 * k1, P); k3 = f(X + dt / 2 * k2, P); k4 = f(X + dt * k3, P)
            X = X + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if i >= TRANSIENT:
                out[i - TRANSIENT] = X
    return out


def library() -> dict[str, tuple[list[dict], np.ndarray]]:
    """All systems x parameter variants, integrated once and cached (independent of tracks)."""
    if CACHE.exists():
        d = np.load(CACHE, allow_pickle=True)
        return d["lib"].item()
    lib = {}
    for name, spec in SYSTEMS.items():
        batch = []
        for v in VARIATIONS:
            p = dict(spec["p"])
            p[spec["vary"]] = round(p[spec["vary"]] * v, 4)
            batch.append(p)
        tr = _integrate(spec, batch)
        keep = [j for j in range(len(batch)) if np.all(np.isfinite(tr[:, j]))
                and np.ptp(tr[N_STEPS // 2:, j], axis=0).min() > 1e-3]   # drop blow-ups / fixed points
        for j in keep:
            t = tr[:, j]
            t = t - (t.max(0) + t.min(0)) / 2
            lib.setdefault(name, ([], []))
            lib[name][0].append(batch[j])
            lib[name][1].append((t / np.abs(t).max()).astype(np.float32))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, lib=np.array(lib, dtype=object))
    return lib


def _raster(P2, n=56, sigma=1.0, bins=4):
    """(R, N, 2) -> oriented occupancy (R, n*n*bins): where the curve is AND which way it runs.
    Returns binary occupancy and a blurred 'near a curve running this way' mask."""
    c = (P2.max(1, keepdims=True) + P2.min(1, keepdims=True)) / 2
    P2 = P2 - c
    P2 = P2 / (np.abs(P2).max((1, 2), keepdims=True) + 1e-9)
    d = np.diff(P2, axis=1)
    ang = np.mod(np.arctan2(d[..., 1], d[..., 0]), np.pi)
    ob = np.minimum((ang / np.pi * bins).astype(int), bins - 1)
    mid = (P2[:, 1:] + P2[:, :-1]) / 2
    ij = np.clip(((mid + 1) / 2 * (n - 1)).round().astype(int), 0, n - 1)
    R = P2.shape[0]
    occ = np.zeros((R, n * n * bins), np.float32)
    flat = (ij[..., 1] * n + ij[..., 0]) * bins + ob + (np.arange(R) * n * n * bins)[:, None]
    occ.reshape(-1)[flat.reshape(-1)] = 1.0
    near = gaussian_filter(occ.reshape(R, n, n, bins), (0, sigma, sigma, 0.5),
                           mode=["constant", "constant", "constant", "wrap"]).reshape(R, -1) > 0.1
    return occ, near.astype(np.float32)


def _score(occA, nearA, occT, nearT):
    """F-score: how much of the attractor lies near the sculpture (precision) and how much
    of the sculpture the attractor covers (recall). Filled blobs fail on precision."""
    prec = (occA @ nearT) / (occA.sum(1) + 1e-9)
    rec = (nearA @ occT) / (occT.sum() + 1e-9)
    return 2 * prec * rec / (prec + rec + 1e-9)


def _grid(step, span=None, center=(0, 0, 0)):
    if span is None:
        eul = [(a, b, c) for a in range(0, 360, step) for b in range(-90, 91, step) for c in range(0, 360, step)]
    else:
        r = range(-span, span + 1, step)
        eul = [(center[0] + a, center[1] + b, center[2] + c) for a in r for b in r for c in r]
    return np.array(eul, float)


def fit(sculpture3d, view_yaw=0.0, view_pitch=0.0, top=3) -> list[AttractorFit]:
    """Best-matching attractors for the sculpture as seen from (view_yaw, view_pitch)."""
    from .formulas import fourier
    target2d = fourier("_", {"shape3d": sculpture3d, "loop_bars": 1, "embed_tau": 0}, 12,
                       view_yaw, view_pitch).points
    occT, nearT = (a[0] for a in _raster(target2d[None]))

    def evaluate(sub, eul):
        Rs = Rotation.from_euler("zyx", eul, degrees=True).as_matrix()
        occA, nearA = _raster(np.einsum("rij,nj->rni", Rs[:, :2, :], sub))
        return _score(occA, nearA, occT, nearT), Rs

    coarse = _grid(45)
    cands = []
    for name, (params, trajs) in library().items():
        for p, tr in zip(params, trajs):
            sub = tr[:: max(1, len(tr) // 2000)]
            for mirror in (False, True):
                s_ = sub * np.array([-1, 1, 1]) if mirror else sub
                sc, _ = evaluate(s_, coarse)
                r = int(np.argmax(sc))
                cands.append((float(sc[r]), name, p, mirror, tr, s_, coarse[r]))
    cands.sort(key=lambda c: -c[0])
    best = []
    for _, name, p, mirror, tr, s_, e0 in cands[:12]:            # refine the most promising
        fine = _grid(10, 20, e0)
        sc, Rs = evaluate(s_, fine)
        r = int(np.argmax(sc))
        best.append((float(sc[r]), name, p, Rs[r], mirror, tr))
    best.sort(key=lambda b: -b[0])
    out, seen = [], set()
    for sim, name, p, R, mirror, tr in best:
        if name in seen:
            continue
        seen.add(name)
        pts = (tr * np.array([-1, 1, 1]) if mirror else tr) @ R.T
        spec = SYSTEMS[name]
        eq = spec["eq"].format(**{k: f"{v:.3g}" for k, v in p.items()})
        out.append(AttractorFit(name, p, R.tolist(), mirror, sim, eq, pts.astype(np.float32)))
        if len(out) == top:
            break
    return out


def best_fits(analysis: dict, cache, stem: str, top=4) -> list[dict]:
    """Top attractor candidates for a stem, cached as JSON in the track's work folder."""
    import json
    f = Path(cache) / f"fits_{stem}.json"
    if f.exists():
        return json.loads(f.read_text())
    out = [{"system": r.system, "params": r.params, "rotation": r.rotation, "mirror": r.mirror,
            "similarity": round(r.similarity, 3), "equation": r.equation}
           for r in fit(analysis["stems"][stem]["shape3d"], top=top)]
    f.write_text(json.dumps(out))
    return out


def points_for(fit_: dict) -> np.ndarray:
    """Re-create a fitted trajectory from the cached library."""
    params, trajs = library()[fit_["system"]]
    j = next(i for i, p in enumerate(params) if all(abs(p[k] - fit_["params"][k]) < 1e-6 for k in p))
    tr = trajs[j] * (np.array([-1, 1, 1]) if fit_["mirror"] else 1)
    return tr @ np.array(fit_["rotation"]).T
