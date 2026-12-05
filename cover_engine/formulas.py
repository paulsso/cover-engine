"""Formula families. Each derives an explicit equation from one stem's sonic profile.

The parameters come from the audio. The director only chooses which family to show,
how many terms (Fourier), and the viewing angle of the 3D sculpture.
"""
from __future__ import annotations

import colorsys
from dataclasses import dataclass

import numpy as np

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FAMILIES = ["fourier", "superformula", "harmonograph"]
# just-intonation ratio for each interval above the dominant pitch (semitones -> p:q)
JUST = {0: (2, 1), 1: (16, 15), 2: (9, 8), 3: (6, 5), 4: (5, 4), 5: (4, 3), 6: (7, 5),
        7: (3, 2), 8: (8, 5), 9: (5, 3), 10: (16, 9), 11: (15, 8)}
INTERVAL_NAMES = {0: "octave", 1: "minor 2nd", 2: "major 2nd", 3: "minor 3rd", 4: "major 3rd",
                  5: "4th", 6: "tritone", 7: "5th", 8: "minor 6th", 9: "major 6th",
                  10: "minor 7th", 11: "major 7th"}


@dataclass
class Formula:
    family: str
    stem: str
    params: dict
    equation: str
    derivation: str
    points: np.ndarray      # (N, 2), roughly in [-1, 1]
    closed: bool


def project(p3, yaw, pitch):
    """Turn the 3D sculpture to a viewing angle, then flatten it."""
    a, b = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return (np.asarray(p3) @ (Rx @ Ry).T)[:, :2]


def _norm(p):
    p = p - (p.max(0) + p.min(0)) / 2
    return p / (np.abs(p).max() + 1e-9)


def fourier(name, stem, k=6, yaw=0.0, pitch=0.0, m=1600) -> Formula:
    p2 = project(stem["shape3d"], yaw, pitch)
    z = p2[:, 0] + 1j * p2[:, 1]
    n = len(z)
    k = int(np.clip(k, 1, n // 2 - 1))
    C = np.fft.fft(z) / n
    terms = [(kk, C[kk % n]) for kk in range(-k, k + 1) if kk != 0]
    scale = sum(abs(c) for _, c in terms) + 1e-9
    terms = [(kk, c / scale) for kk, c in terms]
    t = np.linspace(0, 2 * np.pi, m, endpoint=False)
    zt = sum(c * np.exp(1j * kk * t) for kk, c in terms)
    top = sorted(terms, key=lambda x: -abs(x[1]))[:4]
    eq = "z(t) = " + " + ".join(f"{abs(c):.2f}·e^(i({kk}t{np.angle(c):+.2f}))" for kk, c in top)
    eq += f" + … ({2 * k} terms), t ∈ [0, 2π)"
    return Formula("fourier", name, {"harmonics": k, "yaw": yaw, "pitch": pitch,
                                     "loop_bars": stem["loop_bars"], "tau": stem["embed_tau"]},
                   eq, f"{stem['loop_bars']}-bar loudness loop of the {name} stem, delay-embedded "
                       f"(τ = {stem['embed_tau']}/64 bar) into 3D, viewed at yaw {yaw:.0f}°, "
                       f"pitch {pitch:.0f}°, kept to {k} harmonics",
                   _norm(np.stack([zt.real, zt.imag], 1)), True)


def superformula(name, stem, m_pts=2400) -> Formula:
    hits = stem["hits_per_bar"]
    m = int(np.clip(round(hits) if hits >= 2 else 4, 2, 16))
    n1 = float(np.clip(6.0 / stem["crest"] ** 1.5, 0.25, 12))
    n2 = float(np.clip(0.5 + stem["brightness_hz"] / 1200, 0.5, 12))
    n3 = float(n2 * (1 + min(stem["bar_to_bar_variation"], 1.0)))
    th = np.linspace(0, 2 * np.pi, m_pts, endpoint=False)
    r = (np.abs(np.cos(m * th / 4)) ** n2 + np.abs(np.sin(m * th / 4)) ** n3) ** (-1 / n1)
    r = np.minimum(r, np.percentile(r, 99.5))
    eq = (f"r(θ) = ( |cos({m}θ/4)|^{n2:.2f} + |sin({m}θ/4)|^{n3:.2f} )^(−1/{n1:.2f})")
    return Formula("superformula", name, {"m": m, "n1": round(n1, 3), "n2": round(n2, 3), "n3": round(n3, 3)},
                   eq, f"{m}-fold symmetry = {hits:g} hits per bar; spikiness n1 from attack "
                       f"(crest {stem['crest']}); edges n2/n3 from brightness "
                       f"({stem['brightness_hz']:.0f} Hz) and bar-to-bar variation",
                   _norm(np.stack([r * np.cos(th), r * np.sin(th)], 1)), True)


def harmonograph(name, stem, m_pts=9000) -> Formula:
    iv = int(stem["interval_semitones"])
    p, q = JUST[iv]
    env = np.asarray(stem["envelope"])
    phase = float(2 * np.pi * np.argmax(env) / len(env))
    decay = float(np.clip(0.0018 * stem["crest"], 0.0008, 0.01))
    detune = float(0.006 * (1 - np.clip(stem["pitch_clarity"], 0, 1)))
    cycles = int(np.clip(240 / (p * q), 8, 60))     # complex ratios: fewer passes
    T = 2 * np.pi * cycles
    t = np.linspace(0, T, m_pts)
    damp = np.exp(-decay * t)
    x = np.sin(p * t + phase) * damp
    y = np.sin(q * (1 + detune) * t) * damp
    eq = (f"x(t) = sin({p}t {phase:+.2f})·e^(−{decay:.4f}t),  "
          f"y(t) = sin({q * (1 + detune):.4f}t)·e^(−{decay:.4f}t),  t ∈ [0, {2 * cycles}π]")
    return Formula("harmonograph", name, {"p": p, "q": q, "phase": round(phase, 3),
                                          "decay": round(decay, 5), "detune": round(detune, 5)},
                   eq, f"ratio {p}:{q} = the {INTERVAL_NAMES[iv]} above {stem['dominant_pitch']} "
                       f"(the stem's two strongest pitch classes); phase from where the loop "
                       f"peaks; decay from attack; detune from how unclear the pitch is",
                   _norm(np.stack([x, y], 1)), False)


def build(family, name, stem, detail=6, yaw=0.0, pitch=0.0) -> Formula:
    if family == "superformula":
        return superformula(name, stem)
    if family == "harmonograph":
        return harmonograph(name, stem)
    return fourier(name, stem, detail, yaw, pitch)


def stem_color(stem) -> tuple[float, float, float]:
    """Hue from dominant pitch class on the circle of fifths; saturation from brightness."""
    pos = (stem["dominant_pc"] * 7) % 12
    sat = 0.55 + 0.4 * float(np.clip((stem["brightness_hz"] - 400) / 3000, 0, 1))
    r, g, b = colorsys.hsv_to_rgb(pos / 12, sat, 1.0)
    return (r * 255, g * 255, b * 255)
