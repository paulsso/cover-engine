"""Sheets for the art director (and for you): what each stem does, and its candidate formulas."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .formulas import build, stem_color


def listening_sheet(a: dict, out: Path) -> Path:
    stems = list(a["stems"])
    fig, axes = plt.subplots(len(stems), 3, figsize=(12, 3.0 * len(stems)), dpi=90)
    fig.suptitle(f'{a["track"]}\n{a["tempo_bpm"]} BPM · {a["key"]} · groove bars '
                 f'{a["groove_bars"][0]}–{a["groove_bars"][1]} of {a["n_bars"]}', fontsize=12)
    for r, s in enumerate(stems):
        d = a["stems"][s]
        col = np.array(stem_color(d)) / 255
        ax = axes[r]
        ax[0].fill_between(range(32), d["arc_32"], color=col)
        ax[0].plot(a["mix_arc_32"], color="k", lw=1, alpha=0.5)
        ax[0].set_ylim(0, 1.5)
        ax[0].set_yticks([])
        ax[0].set_title(f'{s} ({d["role"]}): where it plays\n'
                        f'share {d["share_of_groove"]:.0%}, presence {d["presence"]:.0%}, '
                        f'pitch {d["dominant_pitch"]}', fontsize=9)
        env = np.array(d["envelope"])
        ax[1].plot(env, color="k")
        for ph, v in d["hits"]:
            ax[1].axvline(ph * len(env), color=col, alpha=0.3 + 0.6 * v)
        ax[1].set_yticks([])
        ax[1].set_title(f'folded loop: {d["loop_bars"]} bar(s), {len(d["hits"])} hits, '
                        f'crest {d["crest"]}, {d["brightness_hz"]:.0f} Hz', fontsize=9)
        f = build("fourier", s, d, detail=12)
        ax[2].plot(f.points[:, 0], -f.points[:, 1], color="k", lw=1.1)
        ax[2].set_aspect("equal")
        ax[2].axis("off")
        ax[2].set_title("sculpture (delay embedding)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def form_sheet(a: dict, cache, out: Path) -> Path:
    """Per stem: its sculpture, then the best-matching strange attractors (already oriented)."""
    from .attractors import best_fits, points_for
    stems = list(a["stems"])
    fig, axes = plt.subplots(len(stems), 5, figsize=(13, 2.8 * len(stems)), dpi=90, facecolor="black")
    for r, s in enumerate(stems):
        d = a["stems"][s]
        col = np.array(stem_color(d)) / 255
        f = build("fourier", s, d, detail=12)
        cells = [("sculpture", f.points, 1.2)]
        for fit in best_fits(a, cache, s):
            cells.append((f"{fit['system']}  (match {fit['similarity']:.2f})", points_for(fit)[:, :2], 0.15))
        for c in range(5):
            ax = axes[r][c]
            ax.set_facecolor("black"); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if c < len(cells):
                label, p, lw = cells[c]
                p = p - (p.max(0) + p.min(0)) / 2
                ax.plot(p[:, 0], -p[:, 1], color=col, lw=lw)
                ax.set_title(f"{s}: {label}", fontsize=8, color="0.85")
    fig.suptitle("Each stem's sculpture and the strange attractors that best match it", fontsize=11, color="white")
    fig.tight_layout()
    fig.savefig(out, facecolor="black")
    plt.close(fig)
    return out


LETTERS = "ABCDEF"


def contact_sheet(previews: list, tile: int = 800):
    """Candidates side by side, lettered A, B, C ..."""
    from PIL import Image, ImageDraw, ImageFont
    pad, label_h = 24, 70
    sheet = Image.new("RGB", (len(previews) * (tile + pad) + pad, tile + label_h + pad), (24, 24, 26))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=44)
    for i, im in enumerate(previews):
        x = pad + i * (tile + pad)
        sheet.paste(im.resize((tile, tile)), (x, label_h))
        draw.text((x + tile // 2, label_h // 2 + 4), LETTERS[i], fill=(235, 235, 235), font=font, anchor="mm")
    return sheet
