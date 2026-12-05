"""Automatic composer: analysis + attractor fits -> canvas scores. No LLM, fully deterministic.

Every number comes from a rule in style.toml tied to a sound feature, and each score records
the features that drove it (score["derived"]), so a cover can always be explained.
"""
from __future__ import annotations

import copy
import math
import tomllib
from pathlib import Path

import numpy as np

from .analyze import ROOT
from .attractors import best_fits
from .formulas import NOTES

DEFAULTS = {
    "stem": {"min_share": 0.05, "min_presence": 0.3, "prefer": ""},
    "form": {"x": 0.5, "y": 0.42, "size": [0.45, 0.62], "depth": [0.03, 0.22], "weight": [0.9, 1.3],
             "glow_if_crest_above": 2.0},
    "echo": {"count": [2, 6], "decay": [0.5, 0.8], "spread": [0.12, 0.28], "sink": [0.08, 0.16],
             "twist": 6.0, "ripple": [0.1, 0.6]},
    "ground": {"sheen": [0.25, 0.5]},
    "candidates": {"count": 3},
    "finish": {"enabled": True, "strength": 0.7, "control": 0.9, "lock": 0.85, "steps": 30,
               "min_structure": 0.8},
}
# which (stem rank, attractor rank) pairs make up candidates A, B, C ...: contrast first
CANDIDATE_ORDER = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]


def load_style(path: Path | None = None) -> dict:
    style = copy.deepcopy(DEFAULTS)
    path = Path(path) if path else ROOT / "style.toml"
    if path.exists():
        user = tomllib.loads(path.read_text())
        for section, values in user.items():
            style.setdefault(section, {}).update(values)
    return style


def _lerp(rng, t: float) -> float:
    lo, hi = rng
    return lo + (hi - lo) * float(np.clip(t, 0, 1))


def _t(v: float, lo: float, hi: float) -> float:
    """Where v sits between lo and hi, as 0..1 (lo > hi flips the direction)."""
    return float(np.clip((v - lo) / (hi - lo), 0, 1))


def rank_stems(a: dict, cache: Path, style: dict) -> list[tuple[float, str, list]]:
    """Stems that could carry the cover, best first, each with its attractor fits."""
    st = style["stem"]
    ranked = []
    for s, d in a["stems"].items():
        if st["prefer"] and s != st["prefer"]:
            continue
        if d["share_of_groove"] < st["min_share"] or d["presence"] < st["min_presence"]:
            continue
        fits = best_fits(a, cache, s)
        if not fits:
            continue
        score = (d["share_of_groove"] * d["presence"] * (0.5 + d["loop_self_similarity"])
                 * (0.5 + fits[0]["similarity"]))
        ranked.append((score, s, fits))
    if not ranked:                                     # nothing passed: take the loudest stem
        s = max(a["stems"], key=lambda k: a["stems"][k]["share_of_groove"])
        ranked = [(0.0, s, best_fits(a, cache, s))]
    return sorted(ranked, key=lambda r: -r[0])


def score_for(a: dict, stem: str, fit: dict, style: dict) -> dict:
    d = a["stems"][stem]
    f, e, g = style["form"], style["echo"], style["ground"]
    share_t = _t(d["share_of_groove"], 0.05, 0.6)
    bright_t = _t(math.log(max(d["brightness_hz"], 1)), math.log(80), math.log(6000))
    sustain_t = _t(d["crest"], 3.5, 1.2)               # low crest = smooth, sustained sound
    var_t = _t(d["bar_to_bar_variation"], 0.05, 0.6)
    width_t = _t(d["stereo_width"], 0.0, 0.6)
    shares = np.array([s["share_of_groove"] for s in a["stems"].values()]) + 1e-9
    mix_hz = float(np.average([s["brightness_hz"] for s in a["stems"].values()], weights=shares))
    mix_bright_t = _t(math.log(max(mix_hz, 1)), math.log(150), math.log(4000))
    root, _, mode = a["key"].partition(" ")
    pc = NOTES.index(root) if root in NOTES else 0
    minor = mode == "minor"

    form = {
        "stem": stem, "system": fit["system"],
        "mode": "glow" if d["crest"] > f["glow_if_crest_above"] else "line",
        "x": f["x"], "y": f["y"], "size": round(_lerp(f["size"], share_t), 3), "rotation": 0,
        "depth": round(_lerp(f["depth"], 1 - bright_t), 3),
        "weight": round(_lerp(f["weight"], share_t), 3),
        "why": f"the {stem} stem ({d['role']}) carries {d['share_of_groove']:.0%} of the groove; "
               f"its loop matches the {fit['system']} attractor ({fit['similarity']:.2f})",
    }
    echo = {
        "count": int(round(_lerp(e["count"], sustain_t))),
        "decay": round(_lerp(e["decay"], sustain_t), 3),
        "spread": round(_lerp(e["spread"], width_t), 3),
        "sink": round(_lerp(e["sink"], var_t), 3),
        "twist": round(e["twist"] * (-1 if minor else 1), 2),
        "ripple": round(_lerp(e["ripple"], var_t), 3),
    }
    # keep the outermost echo (roughly) on the canvas: a little bleed reads as ripples, cut tails don't
    room = 2 * min(form["x"], 1 - form["x"], form["y"], 1 - form["y"]) * 1.15
    max_scale = room / form["size"]
    if echo["count"] and 1 + echo["spread"] * echo["count"] > max_scale:
        echo["spread"] = round(max(0.03, (max_scale - 1) / echo["count"]), 3)
    ground = {"sheen": round(_lerp(g["sheen"], mix_bright_t), 3), "light_angle": 30 * pc}
    derived = {
        "size, weight": f"share of groove {d['share_of_groove']:.0%}",
        "depth": f"stem brightness {d['brightness_hz']:.0f} Hz",
        "mode": f"crest {d['crest']} ({'punchy → glow' if form['mode'] == 'glow' else 'smooth → line'})",
        "echo count, decay": f"crest {d['crest']} (lower = more sustained)",
        "echo spread": f"stereo width {d['stereo_width']} (capped to stay on the canvas)",
        "echo sink, ripple": f"bar-to-bar variation {d['bar_to_bar_variation']}",
        "echo twist": f"key {a['key']}",
        "sheen": f"mix brightness {mix_hz:.0f} Hz",
        "light angle": f"key root {root}",
    }
    concept = (f"The {stem} stem as a {fit['system']} attractor rising from the oil, "
               f"trailed by {echo['count']} echoes.")
    return {"concept": concept, "ground": ground, "form": form, "echo": echo, "derived": derived}


def candidates(a: dict, cache: Path, style: dict) -> list[dict]:
    """Contrasting scores: best stem, next stem, the best stem as a different attractor, ..."""
    ranked = rank_stems(a, cache, style)
    n = int(np.clip(style["candidates"]["count"], 1, len(CANDIDATE_ORDER)))
    out, seen = [], set()
    for si, fi in CANDIDATE_ORDER:
        if si < len(ranked) and fi < len(ranked[si][2]):
            _, stem, fits = ranked[si]
            key = (stem, fits[fi]["system"])
            if key not in seen:
                seen.add(key)
                out.append(score_for(a, stem, fits[fi], style))
        if len(out) == n:
            break
    return out
