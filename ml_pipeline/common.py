"""Shared utilities for EdgeDepth ML pipeline.

Scientific framing (applies everywhere):
- Depth-Anything-V2-Small predicts affine-invariant *relative inverse depth*,
  not metric metres. Larger values = nearer (inverse-depth convention).
- Fidelity metrics measure drift of a compressed variant vs the FP32
  baseline on per-image min-max normalised [0,1] maps. They are NOT
  accuracy vs LiDAR / ground-truth depth.
- Hazard overlay is a relative near-field heuristic: pixels in a
  lower-centre ROI whose normalised inverse depth exceeds a percentile
  threshold of that ROI. It is not obstacle detection in metres.
"""
from __future__ import annotations
import hashlib, io, json, math, os, platform, re
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_FRAMES = ROOT / "data" / "frames"
VIDEO_FRAMES = ROOT / "data" / "video_frames"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
ASSETS = RESULTS / "assets"
FIGURES = ROOT / "docs" / "figures"
MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PRIMARY = 392          # 28*14
SECONDARY = 518        # 37*14, native preprocessor size
TEMPORAL = 392

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def load_rgb(path, size=PRIMARY) -> np.ndarray:
    """Return HxWx3 uint8 resized (squash) to size x size.

    Fixed square squash is deliberate for fixed-shape mobile export;
    it differs from the HF preprocessor's keep-aspect-ratio default.
    """
    im = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
    return np.asarray(im)

def preprocess(rgb_uint8: np.ndarray) -> np.ndarray:
    """uint8 HxWx3 -> float32 NCHW normalised with ImageNet mean/std."""
    x = rgb_uint8.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

def normalise01(d: np.ndarray) -> np.ndarray:
    d = np.asarray(d, dtype=np.float64)
    lo, hi = float(np.min(d)), float(np.max(d))
    if hi - lo < 1e-12:
        return np.zeros_like(d)
    return (d - lo) / (hi - lo)

def frame_paths():
    return sorted(DATA_FRAMES.glob("*.jpg"))

# ---------- fidelity metrics on normalised [0,1] maps ----------
def _ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Global SSIM (single-window) with standard constants, data_range=1.

    Documented simplification vs windowed SSIM; implemented manually to
    avoid a scikit-image dependency. Same formula for every variant.
    """
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mua, mub = a.mean(), b.mean()
    va, vb = a.var(), b.var()
    cov = ((a - mua) * (b - mub)).mean()
    return float(((2 * mua * mub + C1) * (2 * cov + C2)) /
                 ((mua ** 2 + mub ** 2 + C1) * (va + vb + C2)))

def _sobel_mag(x: np.ndarray) -> np.ndarray:
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    ky = kx.T
    p = np.pad(x, 1, mode="edge")
    gx = sum(kx[i, j] * p[i:i + x.shape[0], j:j + x.shape[1]]
             for i in range(3) for j in range(3))
    gy = sum(ky[i, j] * p[i:i + x.shape[0], j:j + x.shape[1]]
             for i in range(3) for j in range(3))
    return np.hypot(gx, gy)

def _pearson(a, b):
    a, b = a.ravel(), b.ravel()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])

def _spearman(a, b):
    # rank via argsort-of-argsort on a subsample for speed/memory
    a, b = a.ravel(), b.ravel()
    idx = np.linspace(0, a.size - 1, min(a.size, 20000)).astype(int)
    ra = np.argsort(np.argsort(a[idx])).astype(np.float64)
    rb = np.argsort(np.argsort(b[idx])).astype(np.float64)
    return _pearson(ra, rb)

def fidelity(ref01: np.ndarray, pred01: np.ndarray) -> dict:
    """Drift of pred vs ref, both already normalised to [0,1] per image.

    AbsRel here = mean(|pred-ref| / (ref + 0.1)); the +0.1 offset avoids
    blow-up near ref=0 on normalised maps (definition stated in outputs).
    """
    diff = pred01 - ref01
    return {
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "absrel_offset0p1": float(np.mean(np.abs(diff) / (ref01 + 0.1))),
        "pearson": _pearson(ref01, pred01),
        "spearman_subsample20k": _spearman(ref01, pred01),
        "ssim_global": _ssim(ref01, pred01),
        "sobel_gradmag_pearson": _pearson(_sobel_mag(ref01), _sobel_mag(pred01)),
    }

def mean_metrics(per_image: list[dict]) -> dict:
    keys = per_image[0].keys()
    return {k: float(np.nanmean([m[k] for m in per_image])) for k in keys}

# ---------- colour / hazard ----------
def inferno_rgb(x01: np.ndarray) -> np.ndarray:
    """Map [0,1] to Inferno via matplotlib LUT -> uint8 HxWx3."""
    import matplotlib
    lut = (matplotlib.colormaps["inferno"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    return lut[np.clip((x01 * 255).astype(int), 0, 255)]

def hazard_overlay(rgb: np.ndarray, depth01: np.ndarray,
                   percentile: float = 85.0) -> tuple[np.ndarray, dict]:
    """Relative near-field heuristic overlay.

    ROI = lower-centre box (y 55%-100%, x 25%-75%). Threshold = given
    percentile of normalised inverse depth inside ROI. Pixels above it
    (relatively nearer) are tinted red. NOT metric obstacle detection.
    """
    h, w = depth01.shape
    y0, x0, x1 = int(0.55 * h), int(0.25 * w), int(0.75 * w)
    roi = depth01[y0:, x0:x1]
    thr = float(np.percentile(roi, percentile))
    mask = np.zeros_like(depth01, dtype=bool)
    mask[y0:, x0:x1] = roi >= thr
    out = rgb.astype(np.float32).copy()
    out[mask] = 0.45 * out[mask] + 0.55 * np.array([255, 40, 40], dtype=np.float32)
    # ROI border
    out[y0:y0 + 3, x0:x1] = [255, 255, 0]
    out[y0:, x0:x0 + 3] = [255, 255, 0]
    out[y0:, x1 - 3:x1] = [255, 255, 0]
    info = {"roi_y0_frac": 0.55, "roi_x_frac": [0.25, 0.75],
            "percentile": percentile, "threshold_normalised": thr,
            "flagged_frac_of_roi": float(mask[y0:, x0:x1].mean()),
            "definition": "relative near-field heuristic on normalised "
                          "inverse depth; not metric obstacle detection"}
    return out.astype(np.uint8), info

def svg_wrap_image(rgb: np.ndarray, quality: int = 80, max_w: int = 512) -> str:
    """Encode RGB as WebP (JPEG fallback) embedded base64 in an SVG.

    Committed files must be UTF-8 text, hence SVG wrappers.
    """
    import base64
    im = Image.fromarray(rgb)
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    try:
        im.save(buf, "WEBP", quality=quality)
        mime = "image/webp"
    except Exception:
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=quality); mime = "image/jpeg"
    b64 = base64.b64encode(buf.getvalue()).decode()
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{im.width}" '
            f'height="{im.height}" viewBox="0 0 {im.width} {im.height}">'
            f'<image width="{im.width}" height="{im.height}" '
            f'href="data:{mime};base64,{b64}"/></svg>\n')

def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")

def strip_html(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s or "")).strip()

def hardware_info(extra: dict | None = None) -> dict:
    import datetime
    cpu = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip(); break
    except Exception:
        cpu = platform.processor()
    mem_gib = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                mem_gib = round(int(line.split()[1]) / 1024 / 1024, 2)
    except Exception:
        pass
    info = {
        "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "cpu_model": cpu, "logical_cores": os.cpu_count(),
        "ram_gib_total": mem_gib, "os": platform.platform(),
        "kernel": platform.release(), "python": platform.python_version(),
        "snapdragon_695_6gb": "Pending on-device run",
    }
    if extra:
        info.update(extra)
    return info
