# cover-engine

Record covers generated from the music itself. Each track is split into stems; one stem's
repeating loop is unfolded into a 3D "sculpture" (delay embedding), matched to a real
strange attractor (Lorenz, Rössler, Thomas, Aizawa, Halvorsen, Chen, Dadras), and drawn rising
out of black oil, trailed by its own echoes. The attractor's equations are written next to
every cover. An optional local SDXL pass adds a physical oil surface without moving the lines.

Fully local and deterministic: the same track and style always give the same cover.

## Quick start

```bash
cd ~/Projects/cover-engine
source .venv/bin/activate

python -m cover_engine cover path/to/track.mp3          # one track
python -m cover_engine cover a.wav b.flac               # several
python -m cover_engine cover --random 5                 # five random tracks from ~/Music
python -m cover_engine cover track.mp3 --pick B         # use candidate B as the cover
python -m cover_engine cover track.mp3 --no-finish      # skip the SDXL pass (fast)
```

## What you get, in `out/<track>/`

| File | What it is |
|---|---|
| `contact_sheet.jpg` | 3 contrasting candidates (A, B, C): different stems / attractors |
| `candidate_A.json` … | the score behind each candidate (editable) |
| `cover.png` | the chosen candidate at 3000 × 3000 |
| `cover_finished.png` | same, after the SDXL oil-surface pass |
| `cover.formulas.md` | the attractor's equations and how they were derived (liner notes) |
| `cover.json` | the score used, including `derived`: which sound feature set which value |
| `listening_sheet.png`, `form_sheet.png` | what the analysis heard, and the attractor matches per stem |

## Experimenting

1. **Change the rules:** edit `style.toml` (sizes, depths, echo behaviour, finish strength,
   which stem to prefer, number of candidates) and re-run `cover`. Analysis is cached, so
   re-runs take seconds (plus ~20 s for the finish).
2. **Hand-tweak one cover:** copy a `candidate_*.json`, edit it (e.g. change `system`, move
   `x`/`y`, add echoes), then:
   ```bash
   python -m cover_engine render track.mp3 my_version.json
   ```
   Output goes to `out/<track>/my_version.png` (+ `_finished.png`).
3. **Try another style file side by side:** `--style experiments/wide.toml --out out_wide`.

Valid `system` values: `Lorenz`, `Rössler`, `Thomas`, `Aizawa`, `Halvorsen`, `Chen`, `Dadras`
(only those listed in the track's `form_sheet.png` for that stem have a fitted orientation),
or `sculpture` for the raw delay-embedded loop.

## Pipeline

See `docs/pipeline.png` (source: `docs/pipeline.puml`).

1. **Listen** (`analyze.py`): ffmpeg decode → Demucs stems (GPU; CPU if the GPU is busy) →
   beat grid → main 16-bar groove → per-stem loop, loudness envelope, hits, brightness,
   pitch, stereo width → delay embedding into a closed 3D curve.
2. **Fit** (`attractors.py`): match each stem's sculpture against 7 chaotic systems × 3
   parameter settings over all 3D orientations (precision/recall on oriented occupancy).
3. **Compose** (`compose.py`): rule-based, from `style.toml`; picks stems by share × presence ×
   loop regularity × attractor match and derives every parameter from a sound feature.
4. **Paint** (`render.py`): marbled black oil, the attractor with depth-dependent emergence,
   echoes that expand, sink and fade, thin-film fringes and sheen.
5. **Finish** (`finish.py`, optional): SDXL + canny ControlNet image-to-image, guided by the
   form's own lines; the exact lines are locked back in and a structure score checks that the
   published equations still describe the picture.

## Notes

- **GPU memory:** the finish needs ~6 GB of free VRAM. With a game open it retries in a
  low-VRAM mode and, if that still doesn't fit, skips the finish and keeps `cover.png`.
  Re-run later with `render track.mp3 out/<track>/cover.json` to finish it (writes
  `cover_render_finished.png`).
- **Disk:** cached stems are ~70 MB per track in `work/`; delete `work/<track>/` to free it.
- **Licenses:** Demucs (MIT); SDXL base 1.0 (CreativeML Open RAIL++-M, commercial use allowed
  under its use restrictions); the ControlNet and fp16 VAE are from the diffusers/community
  repos on Hugging Face. Check each model card before commercial release.
- The earlier Claude art-director version lives in `archive/` (see `archive/README.md`).
