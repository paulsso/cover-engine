"""Listening stage: track -> stems -> folded loops -> 3D 'sculptures' + features.

Everything here is deterministic. Results are cached in work/<slug>/.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import librosa
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

SEP_SR = 44100          # Demucs native rate
SR = 22050              # analysis rate
HOP = 256               # ~11.6 ms frames
BAR_RES = 64            # points per bar when folding
GROOVE_BARS = 16        # length of the "main groove" window
STEMS = ["drums", "bass", "other", "vocals"]
STEM_ROLE = {"drums": "percussion", "bass": "bass", "other": "pads / synths / chords",
             "vocals": "lead / vocal chops / top line"}

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"


def slugify(path: Path) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", path.stem).strip("-").lower()
    return s[:80] or "track"


def load_audio(path: Path, sr: int) -> np.ndarray:
    """Decode any format via ffmpeg -> float32 (2, n)."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(sr), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).T.copy()


# --------------------------------------------------------------------------- separation

def separate(path: Path, cache: Path) -> dict[str, np.ndarray]:
    """Demucs htdemucs on GPU. Returns stems at SR (stereo). Cached as float16."""
    f = cache / "stems.npz"
    if f.exists():
        d = np.load(f)
        return {k: d[k].astype(np.float32) for k in d.files}

    import torch
    from demucs.pretrained import get_model
    from demucs.apply import apply_model

    mix = load_audio(path, SEP_SR)
    model = get_model("htdemucs")
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wav = torch.from_numpy(mix)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        try:
            out = apply_model(model, ((wav - mean) / std)[None], device=device,
                              split=True, overlap=0.25, progress=True)[0]
        except torch.OutOfMemoryError:                    # GPU busy (e.g. a game): use the CPU
            print("[analyze] GPU memory is taken by another program; separating on the CPU (slower)")
            torch.cuda.empty_cache()
            model.cpu()
            device = "cpu"
            out = apply_model(model, ((wav - mean) / std)[None], device="cpu",
                              split=True, overlap=0.25, progress=True)[0]
    out = (out * std + mean).numpy()
    stems = {name: librosa.resample(out[i], orig_sr=SEP_SR, target_sr=SR, res_type="soxr_hq")
             for i, name in enumerate(model.sources)}
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **{k: v.astype(np.float16) for k, v in stems.items()})
    if device == "cuda":
        torch.cuda.empty_cache()
    return stems


# --------------------------------------------------------------------------- framing

def frame_features(y: np.ndarray) -> dict[str, np.ndarray]:
    mono = y.mean(0)
    side = (y[0] - y[1]) / 2
    rms = librosa.feature.rms(y=mono, frame_length=1024, hop_length=HOP)[0]
    side_rms = librosa.feature.rms(y=side, frame_length=1024, hop_length=HOP)[0]
    S = np.abs(librosa.stft(mono, n_fft=2048, hop_length=HOP))
    cent = librosa.feature.spectral_centroid(S=S, sr=SR)[0]
    onset = librosa.onset.onset_strength(y=mono, sr=SR, hop_length=HOP)
    n = min(len(rms), len(side_rms), len(cent), len(onset))
    return {"rms": rms[:n], "side": side_rms[:n], "cent": cent[:n], "onset": onset[:n]}


def fold_bars(feat: np.ndarray, bar_starts: np.ndarray) -> np.ndarray:
    """Resample a frame feature onto a bar grid -> (n_bars, BAR_RES). Tempo-drift safe."""
    t = librosa.frames_to_time(np.arange(len(feat)), sr=SR, hop_length=HOP)
    rows = []
    for a, b in zip(bar_starts[:-1], bar_starts[1:]):
        rows.append(np.interp(np.linspace(a, b, BAR_RES, endpoint=False), t, feat))
    return np.array(rows)


# --------------------------------------------------------------------------- geometry

def delay_embed_3d(g: np.ndarray, smooth: float) -> tuple[np.ndarray, int]:
    """Takens delay embedding of a periodic signal -> closed 3D curve (unfolding the waveform)."""
    g = gaussian_filter1d(g.astype(np.float64), smooth, mode="wrap")
    z = (g - g.mean()) / (g.std() + 1e-9)
    n = len(z)
    ac = np.array([np.dot(z, np.roll(z, -k)) for k in range(n // 2)]) / n
    zc = np.where(ac < 0)[0]
    tau = int(np.clip(zc[0] if len(zc) else n // 4, 1, n // 4))
    pts = np.stack([z, np.roll(z, -tau), np.roll(z, -2 * tau)], 1)
    pts -= pts.mean(0)
    pts /= np.abs(pts).max() + 1e-9
    return pts, tau


def trajectory_3d(*signals: np.ndarray, smooth: float = 1.5) -> np.ndarray:
    """Closed curve through feature space (e.g. brightness x loudness x attack)."""
    cols = []
    for s in signals:
        s = gaussian_filter1d(s.astype(np.float64), smooth, mode="wrap")
        cols.append((s - s.mean()) / (s.std() + 1e-9))
    pts = np.stack(cols, 1)
    pts -= pts.mean(0)
    return pts / (np.abs(pts).max() + 1e-9)


# --------------------------------------------------------------------------- key

_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def estimate_key(y_mono: np.ndarray) -> tuple[str, float]:
    chroma = librosa.feature.chroma_cqt(y=y_mono, sr=SR, hop_length=2048).mean(1)
    best = ("?", -2.0)
    for i in range(12):
        for prof, mode in ((_MAJ, "major"), (_MIN, "minor")):
            r = np.corrcoef(chroma, np.roll(prof, i))[0, 1]
            if r > best[1]:
                best = (f"{_NOTES[i]} {mode}", r)
    return best[0], float(best[1])


# --------------------------------------------------------------------------- main

def analyze(path: Path, force: bool = False) -> tuple[dict, Path]:
    path = Path(path).expanduser().resolve()
    slug = slugify(path)
    cache = WORK / slug
    out_json = cache / "analysis.json"
    if out_json.exists() and not force:
        return json.loads(out_json.read_text()), cache

    print(f"[analyze] separating stems: {path.name}")
    stems = separate(path, cache)
    mix = sum(stems.values())
    mix_mono = mix.mean(0)

    print("[analyze] beats, loops, sculptures")
    tempo, beats = librosa.beat.beat_track(y=mix_mono, sr=SR, hop_length=HOP, units="time")
    tempo = float(np.atleast_1d(tempo)[0])
    # Closed curves are phase-invariant, so downbeat phase doesn't change their shape.
    bar_starts = beats[::4]
    n_bars = len(bar_starts) - 1
    if n_bars < 8:
        raise RuntimeError("Could not find a stable beat grid (fewer than 8 bars).")

    feats = {s: frame_features(stems[s]) for s in STEMS}
    bars = {s: {k: fold_bars(v, bar_starts) for k, v in feats[s].items()} for s in STEMS}
    bar_rms = {s: bars[s]["rms"].mean(1) for s in STEMS}
    p95 = {s: np.percentile(bar_rms[s], 95) + 1e-9 for s in STEMS}

    # main groove: the window where the most stems play loudest together
    W = min(GROOVE_BARS, n_bars - n_bars % 8) or 8
    score = sum(np.clip(bar_rms[s] / p95[s], 0, 1) for s in STEMS)
    win = np.convolve(score, np.ones(W) / W, mode="valid")
    g0 = int(np.argmax(win))
    groove = slice(g0, g0 + W)

    total_energy = sum(float((bar_rms[s][groove] ** 2).mean()) for s in STEMS) + 1e-12
    out_stems = {}
    for s in STEMS:
        G = bars[s]["rms"][groove]
        # loop length: shortest repeat that is nearly as self-similar as the best
        sims = {}
        for L in (1, 2, 4, 8):
            if W % L or W // L < 2:
                continue
            ch = G.reshape(W // L, L * BAR_RES)
            m = ch.mean(0)
            sims[L] = float(np.mean([np.corrcoef(c, m)[0, 1] if c.std() > 1e-9 else 0 for c in ch]))
        best = max(sims.values())
        L = min(k for k, v in sims.items() if v >= best - 0.04)

        def fold(k):
            return bars[s][k][groove].reshape(W // L, L * BAR_RES)

        env = fold("rms").mean(0)
        variation = float(fold("rms").std(0).mean() / (env.mean() + 1e-9))
        cent = fold("cent").mean(0)
        ons = fold("onset").mean(0)

        on_n = ons / (ons.max() + 1e-9)
        pk, props = find_peaks(on_n, height=0.35, distance=max(2, BAR_RES // 16))
        hits = [[round(float(p) / len(on_n), 4), round(float(h), 3)]
                for p, h in zip(pk, props["peak_heights"])]

        # pitch content of the groove: dominant pitch class + main interval
        a0, a1 = (int(bar_starts[g0] * SR), int(bar_starts[g0 + W] * SR))
        chroma = librosa.feature.chroma_stft(y=stems[s][:, a0:a1].mean(0), sr=SR,
                                             hop_length=2048).mean(1)
        chroma = chroma / (chroma.max() + 1e-9)
        pc1 = int(np.argmax(chroma))
        # partner pitch: strongest pitch class that isn't spill-over from the next semitone
        masked = chroma.copy()
        masked[[pc1, (pc1 + 1) % 12, (pc1 - 1) % 12]] = -1
        pc2 = int(np.argmax(masked))

        shape, tau = delay_embed_3d(env, smooth=1.0 if s == "drums" else 2.0)
        timbre = trajectory_3d(cent, env, ons)
        energy = float((bar_rms[s][groove] ** 2).mean())
        arc = np.interp(np.linspace(0, n_bars - 1, 32), np.arange(n_bars), bar_rms[s] / p95[s])

        out_stems[s] = {
            "role": STEM_ROLE[s],
            "share_of_groove": round(energy / total_energy, 3),
            "presence": round(float((bar_rms[s] > 0.2 * p95[s]).mean()), 3),
            "loop_bars": L,
            "loop_self_similarity": round(sims[L], 3),
            "bar_to_bar_variation": round(variation, 3),
            "crest": round(float(env.max() / (env.mean() + 1e-9)), 2),
            "hits_per_bar": round(len(hits) / L, 2),
            "brightness_hz": round(float(np.average(cent, weights=env + 1e-9)), 0),
            "stereo_width": round(float(bars[s]["side"][groove].mean() / (G.mean() + 1e-9)), 3),
            "dominant_pitch": _NOTES[pc1],
            "dominant_pc": pc1,
            "interval_semitones": (pc2 - pc1) % 12,
            "pitch_clarity": round(float(chroma[pc1] - np.median(chroma)), 3),
            "arc_32": [round(float(a), 2) for a in np.clip(arc, 0, 1.5)],
            "embed_tau": tau,
            # geometry for the renderer (not sent to the director as numbers)
            "envelope": [round(float(v), 5) for v in env],
            "hits": hits,
            "shape3d": np.round(shape, 4).tolist(),
            "timbre3d": np.round(timbre, 4).tolist(),
        }

    key, key_conf = estimate_key(mix_mono)
    mix_bar = sum(bar_rms[s] for s in STEMS)
    result = {
        "track": path.name,
        "slug": slug,
        "duration_s": round(len(mix_mono) / SR, 1),
        "tempo_bpm": round(tempo, 1),
        "key": key,
        "key_confidence": round(key_conf, 2),
        "n_bars": n_bars,
        "groove_bars": [g0, g0 + W],
        "mix_arc_32": [round(float(a), 2) for a in
                       np.interp(np.linspace(0, n_bars - 1, 32), np.arange(n_bars),
                                 mix_bar / (mix_bar.max() + 1e-9))],
        "stems": out_stems,
    }
    out_json.write_text(json.dumps(result))
    print(f"[analyze] {tempo:.1f} BPM, {key}, groove bars {g0}-{g0 + W}")
    return result, cache


def summary_for_director(a: dict) -> dict:
    """Features only: drop raw geometry the director sees as images instead."""
    drop = {"envelope", "shape3d", "timbre3d", "hits"}
    out = {k: v for k, v in a.items() if k != "stems"}
    out["stems"] = {s: {k: v for k, v in d.items() if k not in drop} | {"n_hits_in_loop": len(d["hits"])}
                    for s, d in a["stems"].items()}
    return out
