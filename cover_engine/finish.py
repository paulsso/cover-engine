"""Finishing pass: local SDXL + ControlNet image-to-image adds a physical oil surface.

The procedural render stays the source of truth for shape:
  1. the ControlNet is driven by the render's own line layer, so the model is told where
     every attractor line is;
  2. after generation the procedural lines are locked back in over the result;
  3. a structure score compares edges before/after, so you know the published equations
     still describe the picture.
"""
from __future__ import annotations

import colorsys
import os

import numpy as np
from PIL import Image

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")   # public models, no token needed

MODELS = {
    "base": "stabilityai/stable-diffusion-xl-base-1.0",
    "controlnet": "diffusers/controlnet-canny-sdxl-1.0-small",
    "vae": "madebyollin/sdxl-vae-fp16-fix",                    # avoids NaN/black images in fp16
}
PROMPT = ("macro photograph of an irregular rocky surface covered in black crude oil, faint iridescent "
          "thin-film sheen, thin luminous {colour} scales glowing beneath the oil, deep darkness, "
          "subtle soft reflections, smooth liquid, high detail")
NEGATIVE = ("text, letters, watermark, logo, signature, people, face, animal, objects, bright background, "
            "daylight, cartoon, illustration, painting, 3d render, oversaturated, blurry, fabric, cloth, "
            "canvas texture, woven, knit, crosshatch, hatching, film grain, noise pattern")
_COLOURS = ["red", "orange", "amber", "yellow", "lime green", "green", "emerald", "teal", "cyan",
            "blue", "indigo", "violet", "magenta", "crimson"]

_PIPE = None


def colour_word(rgb) -> str:
    h, _, _ = colorsys.rgb_to_hsv(*(c / 255 for c in rgb))
    return _COLOURS[int(round(h * len(_COLOURS))) % len(_COLOURS)]


def _lum(a: np.ndarray) -> np.ndarray:
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def line_mask(form_rgb: np.ndarray) -> np.ndarray:
    """0..1 mask of where the procedural lines are (bright where the form is drawn)."""
    lum = _lum(form_rgb)
    return np.clip(lum / (np.percentile(lum[lum > 1], 99) + 1e-6 if (lum > 1).any() else 1), 0, 1) ** 0.7


def control_image(form_rgb: np.ndarray, size: int) -> Image.Image:
    """White lines on black, the format the canny ControlNet expects, made from the form itself."""
    m = (line_mask(form_rgb) * 255).astype(np.uint8)
    return Image.fromarray(m).resize((size, size), Image.LANCZOS).convert("RGB")


_LOW_VRAM = False


def load(low_vram: bool = False):
    """SDXL + ControlNet. Normal mode moves whole models to the GPU when needed (~6 GB);
    low-VRAM mode streams them layer by layer (well under 2 GB, several times slower)."""
    global _PIPE, _LOW_VRAM
    if _PIPE is None or low_vram != _LOW_VRAM:
        import torch
        from diffusers import AutoencoderKL, ControlNetModel, StableDiffusionXLControlNetImg2ImgPipeline
        _PIPE = None
        torch.cuda.empty_cache()
        cn = ControlNetModel.from_pretrained(MODELS["controlnet"], variant="fp16", dtype=torch.float16)
        vae = AutoencoderKL.from_pretrained(MODELS["vae"], dtype=torch.float16)
        pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            MODELS["base"], controlnet=cn, vae=vae, variant="fp16", dtype=torch.float16,
            use_safetensors=True)
        if low_vram:
            pipe.enable_sequential_cpu_offload()
            pipe.vae.enable_tiling()
        else:
            pipe.enable_model_cpu_offload()
        pipe.set_progress_bar_config(disable=True)
        _PIPE, _LOW_VRAM = pipe, low_vram
    return _PIPE


def _generate(**kw):
    """Run the pipeline; if the GPU is busy (out of memory), retry in low-VRAM mode."""
    import torch
    try:
        return load(_LOW_VRAM)(**kw).images[0]
    except torch.OutOfMemoryError:
        if _LOW_VRAM:
            raise
        print("[finish] GPU memory is taken by another program; retrying in low-VRAM mode at "
              "768 px (slower)")
        torch.cuda.empty_cache()
        kw["image"] = kw["image"].resize((768, 768), Image.LANCZOS)
        kw["control_image"] = kw["control_image"].resize((768, 768), Image.LANCZOS)
        return load(low_vram=True)(**kw).images[0]


def structure_kept(a: np.ndarray, b: np.ndarray, n: int = 600) -> float:
    """Correlation of edge-strength maps (1.0 = identical geometry)."""
    def edges(x):
        g = np.asarray(Image.fromarray(np.clip(x, 0, 255).astype(np.uint8)).convert("L")
                       .resize((n, n), Image.BILINEAR), np.float32)
        gy, gx = np.gradient(g)
        return np.hypot(gx, gy).ravel()
    ea, eb = edges(a), edges(b)
    return float(np.corrcoef(ea, eb)[0, 1])


def finish(cover: Image.Image, form_rgb: np.ndarray, rgb, seed: int, strength: float = 0.7,
           control: float = 0.9, lock: float = 0.85, steps: int = 30, size: int = 1024):
    """Returns (finished image, raw model output, control image, structure score)."""
    import torch
    ctrl = control_image(form_rgb, size)
    raw = _generate(prompt=PROMPT.format(colour=colour_word(rgb)), negative_prompt=NEGATIVE,
               image=cover.resize((size, size), Image.LANCZOS), control_image=ctrl,
               strength=float(np.clip(strength, 0.05, 0.95)),
               controlnet_conditioning_scale=float(np.clip(control, 0, 1.5)),
               num_inference_steps=steps, guidance_scale=5.0,
               generator=torch.Generator("cpu").manual_seed(seed))

    S = cover.size[0]
    proc = np.asarray(cover, np.float32)
    up = np.asarray(raw.resize((S, S), Image.LANCZOS), np.float32)
    m = line_mask(form_rgb)[..., None] * float(np.clip(lock, 0, 1))
    out = up * (1 - m) + proc * m                                  # lock the exact lines back in
    out += np.random.default_rng(seed).normal(0, 1.1, out.shape[:2]).astype(np.float32)[..., None]
    score = structure_kept(proc, out)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB"), raw, ctrl, score
