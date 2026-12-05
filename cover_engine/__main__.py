"""Cover engine CLI.

  python -m cover_engine cover TRACK [TRACK ...]   full pipeline -> out/<track>/
  python -m cover_engine cover --random 5          five random tracks from ~/Music
  python -m cover_engine cover TRACK --pick B      use candidate B instead of A
  python -m cover_engine render TRACK SCORE.json   re-render a score you edited
  python -m cover_engine analyze TRACK             stems, analysis and sheets only
  python -m cover_engine random                    print a random track path

Options shared by cover/render: --style FILE (default style.toml), --no-finish, --out DIR.
"""
import argparse
import json
import random
import shutil
import time
from pathlib import Path

from .analyze import ROOT, analyze
from .compose import candidates, load_style
from .formulas import stem_color
from .render import _seed, formulas_markdown, render
from .sheet import LETTERS, contact_sheet, form_sheet, listening_sheet

AUDIO = {".mp3", ".wav", ".flac", ".aif", ".aiff", ".ogg", ".m4a"}


def _tracks(args) -> list[Path]:
    tracks = [Path(t).expanduser() for t in args.tracks]
    if args.random:
        pool = [f for f in Path(args.dir).expanduser().rglob("*") if f.suffix.lower() in AUDIO]
        tracks += random.sample(pool, min(args.random, len(pool)))
    if not tracks:
        raise SystemExit("give one or more tracks, or --random N")
    return tracks


def _prepare(track: Path):
    a, cache = analyze(track)
    for name, fn in (("listening_sheet.png", lambda p: listening_sheet(a, p)),
                     ("form_sheet.png", lambda p: form_sheet(a, cache, p))):
        if not (cache / name).exists():
            fn(cache / name)
    return a, cache


def _final(score: dict, a: dict, cache: Path, out_dir: Path, name: str, style: dict, finish: bool):
    """Render at 3000 px, write formulas, and optionally run the finishing pass."""
    img, info, form = render(score, a, cache, S=3000, with_form=True)
    img.save(out_dir / f"{name}.png")
    (out_dir / f"{name}.json").write_text(json.dumps(score, indent=2))
    (out_dir / f"{name}.formulas.md").write_text(formulas_markdown(info, score, a))
    print(f"  {out_dir / (name + '.png')}")
    if not finish:
        return
    import torch
    from .finish import finish as run_finish
    fs = style["finish"]
    try:
        out, raw, ctrl, kept = run_finish(img, form, stem_color(a["stems"][score["form"]["stem"]]),
                                          _seed(a["slug"]), fs["strength"], fs["control"], fs["lock"],
                                          int(fs["steps"]))
    except torch.OutOfMemoryError:
        print("  finishing pass skipped: not enough free GPU memory even in low-VRAM mode. "
              "Close GPU-heavy programs and re-run, or use --no-finish.")
        return
    out.save(out_dir / f"{name}_finished.png")
    print(f"  {out_dir / (name + '_finished.png')}  (structure kept {kept:.2f})")
    if kept < fs["min_structure"]:
        print("  warning: the finish drifted from the geometry; lower [finish] strength or raise "
              "lock in style.toml so the published equations still describe the cover")


def cmd_cover(args, style):
    finish = style["finish"]["enabled"] and not args.no_finish
    for i, track in enumerate(_tracks(args), 1):
        t0 = time.time()
        print(f"[{i}] {track.name}")
        a, cache = _prepare(track)
        out_dir = Path(args.out) / a["slug"]
        out_dir.mkdir(parents=True, exist_ok=True)
        for sheet in ("listening_sheet.png", "form_sheet.png"):
            shutil.copy(cache / sheet, out_dir / sheet)
        cands = candidates(a, cache, style)
        previews = []
        for letter, sc in zip(LETTERS, cands):
            (out_dir / f"candidate_{letter}.json").write_text(json.dumps(sc, indent=2))
            previews.append(render(sc, a, cache, S=900)[0])
            print(f"  {letter}: {sc['concept']}")
        contact_sheet(previews).save(out_dir / "contact_sheet.jpg", quality=90)
        pick = args.pick.upper()
        if pick not in LETTERS[:len(cands)]:
            raise SystemExit(f"--pick {pick}: only {LETTERS[:len(cands)]} exist for this track")
        _final(cands[LETTERS.index(pick)], a, cache, out_dir, "cover", style, finish)
        print(f"  done in {time.time() - t0:.0f}s -> {out_dir}")


def cmd_render(args, style):
    a, cache = _prepare(Path(args.track).expanduser())
    out_dir = Path(args.out) / a["slug"]
    out_dir.mkdir(parents=True, exist_ok=True)
    score = json.loads(Path(args.score).read_text())
    name = Path(args.score).stem
    if (out_dir / f"{name}.json").resolve() == Path(args.score).resolve():
        name += "_render"                                  # don't overwrite the score being read
    _final(score, a, cache, out_dir, name, style, style["finish"]["enabled"] and not args.no_finish)


def main():
    ap = argparse.ArgumentParser(prog="cover_engine", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--style", default=str(ROOT / "style.toml"))
    common.add_argument("--out", default=str(ROOT / "out"))
    common.add_argument("--no-finish", action="store_true", help="skip the SDXL finishing pass")

    p = sub.add_parser("cover", parents=[common], help="full pipeline")
    p.add_argument("tracks", nargs="*")
    p.add_argument("--random", type=int, default=0, help="add N random tracks from --dir")
    p.add_argument("--dir", default="~/Music")
    p.add_argument("--pick", default="A", help="which candidate becomes the cover (A, B, C ...)")
    p = sub.add_parser("render", parents=[common], help="re-render an edited score")
    p.add_argument("track"); p.add_argument("score")
    p = sub.add_parser("analyze", help="stems, analysis and sheets only"); p.add_argument("track")
    p = sub.add_parser("random", help="print a random track"); p.add_argument("--dir", default="~/Music")
    args = ap.parse_args()

    if args.cmd == "random":
        pool = [f for f in Path(args.dir).expanduser().rglob("*") if f.suffix.lower() in AUDIO]
        print(random.choice(pool))
    elif args.cmd == "analyze":
        a, cache = _prepare(Path(args.track).expanduser())
        print(f"{cache / 'analysis.json'}\n{cache / 'listening_sheet.png'}\n{cache / 'form_sheet.png'}")
    else:
        style = load_style(args.style)
        (cmd_cover if args.cmd == "cover" else cmd_render)(args, style)


if __name__ == "__main__":
    main()
