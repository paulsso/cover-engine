"""Art director: Claude reads the listening sheets, writes a canvas score, looks at the
render, and revises it. The palette, signs and schema are fixed, so it arranges but
cannot leave the visual identity."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import anthropic
from PIL import Image

from .analyze import STEMS, ROOT, summary_for_director
from .render import FORMS, MODES, formulas_markdown, render

MODEL = "claude-opus-5-5"


def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


_NUM = {"type": "number"}
SCORE_SCHEMA = _obj({
    "critique": {"type": "string"},
    "concept": {"type": "string"},
    "ground": _obj({"sheen": _NUM, "light_angle": _NUM}),
    "form": _obj({
        "stem": {"type": "string", "enum": STEMS},
        "system": {"type": "string", "enum": FORMS},
        "mode": {"type": "string", "enum": MODES},
        "x": _NUM, "y": _NUM, "size": _NUM, "rotation": _NUM, "depth": _NUM, "weight": _NUM,
        "why": {"type": "string"},
    }),
    "echo": _obj({"count": {"type": "integer"}, "spread": _NUM, "sink": _NUM, "decay": _NUM,
                  "twist": _NUM, "ripple": _NUM}),
})

ROLE = """You are the art director for a music producer's record covers. Each cover is a
square of black oil with ONE luminous form rising from beneath the surface, followed by its
own echoes sinking away from it. The form is a strange attractor: a real chaotic dynamical
system, matched to the "sculpture" of one stem of the track (that stem's loop unfolded into
3D by delay embedding). The visual identity is fixed by the directive below; your job is
choosing the stem and the attractor, composition, depth and the echo.

What you receive:
- A listening sheet: per stem (drums, bass, other = pads/synths, vocals = lead/top line),
  where it plays across the track, its folded loop with hit positions, and its sculpture.
- A form sheet: per stem, its sculpture and the strange attractors whose shape best matches
  it (already oriented to match; "match" is a rough geometric score, trust your eye over it).
- The numeric listening report.

Choose the stem that best carries the track (usually a dominant, characterful loop), then
the attractor that most truly resembles its sculpture ("sculpture" draws the raw curve
instead). Colour is fixed per stem.

Score fields (canvas coordinates 0..1, x right, y DOWN):
- form.size: diameter as a fraction of the canvas (0.3-0.9). rotation: degrees.
- form.depth: 0 = just under the surface (sharp, bright) .. 1 = deep (blurred, dim). The
  form itself usually sits shallow (0.05-0.3) so it reads as emerging.
- form.weight: line width (0.5 fine .. 1 normal .. 2 bold). mode: line or glow (adds a halo).
- echo: the form repeated like a delay tail or a ripple on oil. count 0-8; spread = size
  change per echo (+0.1 grows outward like a ripple, negative shrinks inward); sink = extra
  depth per echo (0.05-0.2); decay = brightness kept per echo (0.4-0.8); twist = degrees of
  rotation per echo; ripple 0-1 = how much each echo wobbles. Let the music suggest it:
  a long reverb or delay tail wants more, slower-decaying echoes; a dry, tight track fewer.
- ground.sheen: 0 matte black .. 1 visible oily iridescence and glints (keep it vague, 0.2-0.5).
  ground.light_angle: direction of the light catching the slick, in degrees.
- form.why: one short phrase tying the form to the sound.
- concept: one or two sentences. critique: empty on the first score; afterwards, what you
  saw in the render and what you changed.

Rules: exactly one form. Mostly black; keep a calm dark band for the title. Respect the
directive over your own taste."""


def _img_block(img: Image.Image, max_side=1400, fmt="PNG") -> dict:
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, fmt, quality=90) if fmt == "JPEG" else img.save(buf, fmt)
    return {"type": "image", "source": {"type": "base64", "media_type": f"image/{fmt.lower()}",
                                        "data": base64.standard_b64encode(buf.getvalue()).decode()}}


LETTERS = "ABCDEF"


def candidates_schema(n: int) -> dict:
    return _obj({"candidates": {"type": "array", "items": SCORE_SCHEMA,
                                "description": f"exactly {n} contrasting scores"}})


def pick_schema(n: int) -> dict:
    return _obj({"chosen": {"type": "string", "enum": list(LETTERS[:n])}, "score": SCORE_SCHEMA})


def _ask(client, system, messages, effort, schema):
    with client.beta.messages.stream(
        model=MODEL,
        max_tokens=32000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if a request is declined, the API retries on a suitable model
        system=system,
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        messages=messages,
    ) as stream:
        msg = stream.get_final_message()
    if msg.stop_reason == "refusal":
        raise RuntimeError(f"Director declined: {msg.stop_details}")
    if msg.stop_reason == "max_tokens":
        raise RuntimeError("Director ran out of output tokens.")
    text = next(b.text for b in msg.content if b.type == "text")
    return msg, json.loads(text)


def contact_sheet(previews: list[Image.Image], tile=800) -> Image.Image:
    """Candidates side by side, lettered A, B, C ..."""
    from PIL import ImageDraw, ImageFont
    pad, label_h = 24, 70
    sheet = Image.new("RGB", (len(previews) * (tile + pad) + pad, tile + label_h + pad), (24, 24, 26))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=44)
    for i, im in enumerate(previews):
        x = pad + i * (tile + pad)
        sheet.paste(im.resize((tile, tile)), (x, label_h))
        draw.text((x + tile // 2, label_h // 2 + 4), LETTERS[i], fill=(235, 235, 235), font=font, anchor="mm")
    return sheet


CRITIQUE = ("Critique it hard against the directive and the listening report (does it read as a "
            "thumbnail? does it feel like a form rising from under oil, trailed by its echoes? does "
            "the attractor still carry the character of the stem? anything to remove?), then return ")


def _save(rdir: Path, name: str, score: dict, analysis: dict, cache: Path, size: int) -> Image.Image:
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / f"{name}.json").write_text(json.dumps(score, indent=2))
    preview, info = render(score, analysis, cache, S=size)
    preview.save(rdir / f"{name}.jpg", quality=90)
    (rdir / f"{name}.formulas.md").write_text(formulas_markdown(info, score, analysis))
    return preview


def direct(analysis: dict, cache: Path, sheet: Path, form_sheet: Path, title: str | None,
           rounds: int = 2, candidates: int = 3, effort: str = "high",
           preview_size: int = 1200) -> tuple[dict, Path]:
    """Round 0: N contrasting scores -> contact sheet. Round 1: pick one and revise it.
    Rounds 2..: keep refining the pick against its render."""
    client = anthropic.Anthropic()
    directive = (ROOT / "directive.md").read_text()
    system = [{"type": "text", "text": ROLE + "\n\n# DIRECTIVE\n\n" + directive,
               "cache_control": {"type": "ephemeral"}}]
    n = int(min(max(candidates, 1), len(LETTERS)))
    rounds = max(rounds, 1)

    summary = json.dumps(summary_for_director(analysis), indent=1)
    messages = [{"role": "user", "content": [
        _img_block(Image.open(sheet)),
        _img_block(Image.open(form_sheet)),
        {"type": "text", "text": f"Release title: {title or analysis['track']}\n\n"
                                 f"Listening report:\n{summary}\n\n"
                                 f"Write {n} genuinely contrasting first scores. Make them differ in "
                                 f"the ideas that matter (which stem or attractor carries the track, scale "
                                 f"and placement, a shallow bright form vs. a deep submerged one, a long "
                                 f"slow echo vs. a tight one), not in small parameter tweaks."},
    ]}]

    msg, out = _ask(client, system, messages, effort, candidates_schema(n))
    cands = out["candidates"][:n]
    r0 = cache / "round_0"
    previews = []
    for i, sc in enumerate(cands):
        previews.append(_save(r0, f"candidate_{LETTERS[i]}", sc, analysis, cache, preview_size))
        print(f"[director] candidate {LETTERS[i]}: {sc['concept']}")
    cs = contact_sheet(previews)
    cs.save(r0 / "contact_sheet.jpg", quality=90)

    messages.append({"role": "assistant", "content": msg.content})
    messages.append({"role": "user", "content": [
        _img_block(cs, max_side=2400, fmt="JPEG"),
        {"type": "text", "text": f"These are the renders of your {len(cands)} candidates, lettered in "
                                 f"order. Pick the strongest as a cover for this track. {CRITIQUE}the "
                                 f"complete revised score for the one you chose."},
    ]})
    score = None
    for r in range(1, rounds + 1):
        if r == 1:
            msg, out = _ask(client, system, messages, effort, pick_schema(len(cands)))
            score = out["score"]
            print(f"[director] picked {out['chosen']}")
        else:
            msg, score = _ask(client, system, messages, effort, SCORE_SCHEMA)
        preview = _save(cache / f"round_{r}", "score", score, analysis, cache, preview_size)
        print(f"[director] round {r}: {score['concept']}\n           critique: {score['critique']}")
        if r == rounds:
            break
        messages.append({"role": "assistant", "content": msg.content})
        messages.append({"role": "user", "content": [
            _img_block(preview, fmt="JPEG"),
            {"type": "text", "text": f"This is the render of your revised score. {CRITIQUE}the complete "
                                     f"revised score."},
        ]})
    return score, cache / f"round_{rounds}" / "score.json"
