"""Draw docs/pipeline.png: the UML activity diagram from docs/pipeline.puml, with matplotlib
(no PlantUML install needed). Run:  .venv/bin/python docs/draw_pipeline.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

LANES = ["CLI", "Listening\nanalyze.py", "Attractor fitting\nattractors.py · sheet.py",
         "Composer\ncompose.py · style.toml", "Painter\nrender.py"]
LW = 3.3                                    # lane width
LANE_BG = ["#f4f4f6", "#eef3fb", "#f1f8f0", "#fbf3ea", "#f6eff9"]
ACCENT = ["#555a66", "#2f5fa8", "#2e7d32", "#c06a12", "#7b3fa0"]

# (id, lane, kind, text)  -- kinds: start end action file decision merge
NODES = [
    ("start", 0, "start", ""),
    ("cli", 0, "action", "python -m cover_engine\ncover TRACK … [--pick B]\n(or: render TRACK score.json)"),
    ("load", 1, "action", "load_audio()\nffmpeg → 44.1 kHz stereo"),
    ("cached", 1, "decision", "stems.npz\ncached?"),
    ("sep", 1, "action", "separate()\nDemucs htdemucs on GPU\n→ drums · bass · other · vocals"),
    ("m1", 1, "merge", ""),
    ("beat", 1, "action", "beat_track() → bar grid\nfind main 16-bar groove"),
    ("fold", 1, "action", "per stem: fold loop (1/2/4/8 bars)\nenvelope · hits · brightness · pitch"),
    ("embed", 1, "action", "delay_embed_3d()\nloop → closed 3D “sculpture”"),
    ("ajson", 1, "file", "analysis.json"),
    ("lib", 2, "action", "library()\n7 chaotic systems × 3 params\n(RK4, cached once)"),
    ("fits", 2, "action", "best_fits() per stem\nrotation search, oriented F-score"),
    ("fjson", 2, "file", "fits_<stem>.json"),
    ("sheets", 2, "action", "listening_sheet() + form_sheet()"),
    ("pngs", 2, "file", "listening_sheet.png\nform_sheet.png"),
    ("cmd", 3, "decision", "command?"),
    (("compose", "hand"), (3, 0), ("action", "file"),
     ("candidates(): rank stems × fits\nscore_for(): every value from a\nsound feature via style.toml",
      "hand-edited\nscore.json")),
    ("preview", 4, "action", "render() 900 px previews\n→ contact_sheet.jpg\n+ candidate_A/B/C.json"),
    ("pick", 3, "action", "pick candidate\n(--pick, default A)"),
    ("m2", 4, "merge", ""),
    ("oil", 4, "action", "Oil(): domain-warped slick\n(seeded by track)"),
    ("form", 4, "action", "form_points()\nattractor trajectory\nfrom fit (stem · system)"),
    ("echo", 4, "action", "for echo k = n … 0:\nscale · twist · ripple → refract\ndraw → submerge(depth) → fade"),
    ("surface", 4, "action", "oil.surface(): darken · thin-film\nfringes · specular sheen · vignette\n+ dither / grain"),
    ("cover", 4, "file", "cover.png (3000 × 3000)\ncover.formulas.md"),
    ("finq", 4, "decision", "--finish?"),
    ("finish", 4, "action", "finish(): SDXL + ControlNet\nimg2img, guided by the form's lines\nlock lines back · structure check"),
    ("fpng", 4, "file", "cover_finished.png"),
    ("m3", 4, "merge", ""),
    ("end", 4, "end", ""),
]


def size(kind, text):
    lines = text.count("\n") + 1
    if kind == "start" or kind == "end":
        return 0.4, 0.4
    if kind == "merge":
        return 0.45, 0.45
    if kind == "decision":
        return 1.9, 1.0
    return 2.95, 0.27 * lines + 0.36


# ---- layout: one row per entry, lanes as columns
pos = {}                                     # id -> (cx, cy, w, h, kind, text)
y = -1.25
for entry in NODES:
    ids, lanes, kinds, texts = entry
    if not isinstance(ids, tuple):
        ids, lanes, kinds, texts = (ids,), (lanes,), (kinds,), (texts,)
    h_row = max(size(k, t)[1] for k, t in zip(kinds, texts))
    for i, l, k, t in zip(ids, lanes, kinds, texts):
        w, h = size(k, t)
        pos[i] = (l * LW + LW / 2, y - h_row / 2, w, h, k, t)
    y -= h_row + 0.42
H = -y + 1.2
W = LW * len(LANES)

fig = plt.figure(figsize=(W * 0.78, H * 0.78), dpi=130)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(-H, 0.9)
ax.axis("off")

# lanes
for i, name in enumerate(LANES):
    ax.add_patch(Rectangle((i * LW, -H), LW, H + 0.15, fc=LANE_BG[i], ec="#c9c9d1", lw=1))
    ax.add_patch(Rectangle((i * LW, -0.75), LW, 0.9, fc=ACCENT[i], ec="none"))
    ax.text(i * LW + LW / 2, -0.3, name, ha="center", va="center", color="white",
            fontsize=10.5, fontweight="bold", linespacing=1.15)
ax.text(W / 2, 0.55, "Cover generation pipeline · UML activity diagram", ha="center",
        va="center", fontsize=14, fontweight="bold", color="#222")


def bottom(i):
    cx, cy, w, h, *_ = pos[i]
    return cx, cy - h / 2


def top(i):
    cx, cy, w, h, *_ = pos[i]
    return cx, cy + h / 2


def side(i, s):
    cx, cy, w, h, *_ = pos[i]
    return cx + s * w / 2, cy


# nodes
for i, (cx, cy, w, h, k, t) in pos.items():
    lane = int(cx // LW)
    col = ACCENT[lane]
    if k == "start":
        ax.add_patch(Circle((cx, cy), 0.18, fc="#222", ec="none"))
    elif k == "end":
        ax.add_patch(Circle((cx, cy), 0.2, fc="white", ec="#222", lw=1.6))
        ax.add_patch(Circle((cx, cy), 0.12, fc="#222", ec="none"))
    elif k in ("decision", "merge"):
        ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)],
                             fc="white", ec=col, lw=1.4))
        if t:
            ax.text(cx, cy, t, ha="center", va="center", fontsize=8.2, color="#222", linespacing=1.1)
    elif k == "file":
        ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc="white", ec=col, lw=1.2, ls=(0, (4, 2))))
        ax.text(cx, cy + h / 2 - 0.13, "«file»", ha="center", va="center", fontsize=6.8, color=col)
        ax.text(cx, cy - 0.06, t, ha="center", va="center", fontsize=8.6, color="#222",
                family="monospace", linespacing=1.15)
    else:
        ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                    boxstyle="round,pad=0,rounding_size=0.16",
                                    fc="white", ec=col, lw=1.4))
        ax.text(cx, cy, t, ha="center", va="center", fontsize=8.6, color="#222", linespacing=1.2)


def arrow(path, label=None, label_at=0, dx=0.08, dy=0.12, color="#333"):
    xs, ys = zip(*path)
    ax.plot(xs, ys, color=color, lw=1.2, solid_capstyle="round")
    ax.annotate("", xy=path[-1], xytext=path[-2],
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, mutation_scale=12))
    if label:
        (x0, y0) = path[label_at]
        ax.text(x0 + dx, y0 + dy, label, fontsize=7.8, color="#444", style="italic",
                ha="left", va="bottom")


def auto(a, b, label=None):
    (sx, sy), (tx, ty) = bottom(a), top(b)
    if abs(sx - tx) < 1e-6:
        arrow([(sx, sy), (tx, ty)], label, dx=0.1, dy=-0.3)
    else:
        mid = (sy + ty) / 2
        arrow([(sx, sy), (sx, mid), (tx, mid), (tx, ty)], label)


seq = ["start", "cli", "load", "cached"]
for a, b in zip(seq, seq[1:]):
    auto(a, b)
auto("cached", "sep", "no")
r = side("cached", 1)
xr = pos["cached"][0] + 1.35
arrow([r, (xr, r[1]), (xr, pos["m1"][1]), side("m1", 1)], "yes", 0, dx=0.05, dy=0.05)
for a, b in [("sep", "m1"), ("m1", "beat"), ("beat", "fold"), ("fold", "embed"), ("embed", "ajson"),
             ("ajson", "lib"), ("lib", "fits"), ("fits", "fjson"), ("fjson", "sheets"),
             ("sheets", "pngs"), ("pngs", "cmd")]:
    auto(a, b)
auto("cmd", "compose", "cover")
l = side("cmd", -1)
arrow([l, (pos["hand"][0], l[1]), top("hand")], "render", 0, dx=-0.85, dy=0.05)
auto("compose", "preview")
auto("preview", "pick")
pr = side("pick", 1)
arrow([pr, (pos["m2"][0], pr[1]), top("m2")])
hb = bottom("hand")
arrow([hb, (hb[0], pos["m2"][1]), side("m2", -1)])
for a, b in [("m2", "oil"), ("oil", "form"), ("form", "echo"), ("echo", "surface"),
             ("surface", "cover"), ("cover", "finq")]:
    auto(a, b)
auto("finq", "finish", "yes")
for a, b in [("finish", "fpng"), ("fpng", "m3"), ("m3", "end")]:
    auto(a, b)
fr = side("finq", 1)
xf = pos["finq"][0] + 1.58
arrow([fr, (xf, fr[1]), (xf, pos["m3"][1]), side("m3", 1)], "no", 0, dx=0.05, dy=0.05)

ax.add_patch(Rectangle((0, -H), W, 0.85, fc="white", ec="#c9c9d1", lw=1, zorder=3))
ax.text(0.2, -H + 0.42,
        "«file» nodes: cache in work/<track>/, results in out/<track>/. A score holds: stem, attractor system, "
        "position, size, depth, weight, echo (count, spread, sink, decay, twist, ripple), sheen, light angle.",
        fontsize=8, color="#555", va="center", zorder=4)

out = Path(__file__).with_name("pipeline.png")
fig.savefig(out, dpi=130)
print(out)
