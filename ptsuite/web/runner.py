"""Run the full pipeline on an uploaded image stack (local app only).

The upload is written to a temporary file and read with ptsuite.image_io.ImageLoader
(tifffile for TIFF/OME-TIFF stacks, nd2reader for .nd2, OpenCV for single images),
then processed by ptsuite.pipeline.run_pipeline exactly as the desktop app does.
Coordinates are pixel indices (x = column, y = row, pixel-centre convention);
no pixel size is applied (the engine works in pixels and frames).
"""
import base64
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from ..image_io import ImageLoader
from ..pipeline import run_pipeline
from .demo import desktop_parameters, summarise_run

MAX_FRAMES = 2000
MAX_PIXELS = 400_000_000          # frames x height x width
SUFFIXES = {".tif", ".tiff", ".nd2", ".png", ".jpg", ".jpeg", ".bmp"}
METHODS = {"detection": {"deepsinse", "ppi", "classical"},
           "tracking": {"spinn", "deep_spt", "classical"},
           "classification": {"dl_mss", "atrack", "hmm", "classical"}}


class RunError(ValueError):
    """A problem with the user's file or parameters (shown to the user)."""


def parse_parameters(text):
    """Merge user JSON {section: {key: value}} over the desktop defaults, validating method names and numbers."""
    params = desktop_parameters()
    if not text:
        return params
    try:
        user = json.loads(text)
    except json.JSONDecodeError as e:
        raise RunError(f"parameters are not valid JSON: {e}")
    for section, values in (user or {}).items():
        if section not in params or not isinstance(values, dict):
            raise RunError(f"unknown parameter section: {section}")
        for k, v in values.items():
            if k == "method":
                if v not in METHODS.get(section, ()):
                    raise RunError(f"unknown {section} method: {v}")
            elif not isinstance(v, (int, float)) or isinstance(v, bool) or not np.isfinite(v):
                raise RunError(f"{section}.{k} must be a number")
            params[section][k] = v
    return params


def load_stack(name, data):
    suffix = Path(name or "").suffix.lower()
    if suffix not in SUFFIXES:
        raise RunError(f"unsupported file type '{suffix}': use TIFF/OME-TIFF, ND2, PNG or JPEG")
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / ("upload" + suffix)
        f.write_bytes(data)
        images, meta = ImageLoader.load_image_sequence(str(f))
    images = np.asarray(images)
    if images.size == 0:
        raise RunError("could not read any image data from the file")
    if images.ndim == 2:
        images = images[np.newaxis]
    if images.ndim != 3:
        raise RunError(f"expected a single-channel stack (frames, height, width), got shape {list(images.shape)}")
    if images.shape[0] > MAX_FRAMES or images.size > MAX_PIXELS:
        raise RunError(f"stack too large ({list(images.shape)}); limit {MAX_FRAMES} frames, {MAX_PIXELS:,} pixels")
    return images, meta


def preview_png(images):
    """Maximum projection scaled to 8 bit (0.5-99.8 percentile) as a base64 PNG."""
    mp = images.max(axis=0).astype(np.float64)
    lo, hi = np.percentile(mp, [0.5, 99.8])
    img = np.clip((mp - lo) / (hi - lo + 1e-12) * 255, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def run_upload(name, data, params_text):
    params = parse_parameters(params_text)
    images, meta = load_stack(name, data)
    results = run_pipeline(images, params)
    out = summarise_run(results, int(images.shape[0]))
    out.update({"file": name, "shape": list(images.shape), "dtype": str(images.dtype),
                "preview": preview_png(images),
                "units": "pixels and frames (pixel size and frame interval are not applied by the engine)"})
    return out
