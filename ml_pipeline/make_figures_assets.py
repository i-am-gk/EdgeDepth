"""Generate SVG figures (docs/figures/) and web visual assets
(results/assets/*.svg wrapping base64 WebP; text-only for GitHub).

Figures: compression_pareto, qualitative_grid, error_heatmaps,
temporal_flicker_curve. Assets: 6-8 scenes x {rgb, depth_fp32_gray,
depth_fp32_inferno, depth_int8_inferno, error, hazard} + temporal
Raw|EMA|Adaptive composites (every 4th frame) + manifest.json.
All numbers read from results/*.json / cached predictions — nothing
hand-entered. Depth = relative inverse depth, not metres.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import (ASSETS, FIGURES, MODELS, PRIMARY, RESULTS, VIDEO_FRAMES,
                    frame_paths, hazard_overlay, inferno_rgb, load_rgb,
                    svg_wrap_image, write_json)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})

def load_cache():
    z = np.load(MODELS / "pred_cache.npz")
    paths = frame_paths()
    def get(name):
        return [z[f"{name}_{i}"] for i in range(len(paths))] \
            if f"{name}_0" in z else None
    return paths, get

def pareto(bench):
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for name, r in bench["variants"].items():
        if r["input_size"] != PRIMARY:
            continue
        fid = r.get("fidelity_vs_onnx_fp32")
        mae = 0.0 if isinstance(fid, str) else fid["mae"]
        ax.scatter(r["file_mb"], mae, s=70)
        ax.annotate(f"{name}\n{r['latency']['mean_ms']:.0f} ms",
                    (r["file_mb"], mae), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Model file size (MB)")
    ax.set_ylabel("Fidelity drift vs ONNX FP32: MAE on normalised [0,1] maps")
    ax.set_title("Compression vs fidelity drift (392x392, CPU host; "
                 "not LiDAR accuracy)")
    ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(FIGURES / "compression_pareto.svg"); plt.close(fig)

SCENE_IDX = [0, 5, 6, 11, 10, 8, 3, 9]  # curated diverse scenes
def qualitative(paths, get, n=4):
    fp32, int8 = get("onnx_fp32_392"), get("onnx_int8_dynamic_392")
    cols = 4 if int8 else 3
    fig, axes = plt.subplots(n, cols, figsize=(3 * cols, 2.6 * n))
    for row, i in enumerate(SCENE_IDX[:n]):
        rgb = load_rgb(paths[i], PRIMARY)
        panels = [(rgb, "RGB"),
                  (inferno_rgb(fp32[i]), "FP32 rel. inv. depth")]
        if int8:
            panels.append((inferno_rgb(int8[i]), "INT8 dynamic"))
        err = np.abs(fp32[i] - (int8[i] if int8 else fp32[i]))
        panels.append((inferno_rgb(err / max(err.max(), 1e-9)),
                       "|FP32-INT8| (scaled)"))
        for j, (img, title) in enumerate(panels):
            axes[row, j].imshow(img); axes[row, j].set_title(
                f"{paths[i].stem} — {title}" if j == 0 else title, fontsize=8)
            axes[row, j].axis("off")
    fig.suptitle("Relative inverse depth (affine-invariant, not metres); "
                 "Inferno: bright = nearer")
    fig.tight_layout()
    fig.savefig(FIGURES / "qualitative_grid.svg"); plt.close(fig)

def error_heatmaps(paths, get, n=4):
    fp32, int8 = get("onnx_fp32_392"), get("onnx_int8_dynamic_392")
    if not int8:
        return
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 2.8))
    for col, i in enumerate(SCENE_IDX[:n]):
        err = np.abs(fp32[i] - int8[i])
        im = axes[col].imshow(err, cmap="inferno", vmin=0, vmax=0.25)
        axes[col].set_title(f"{paths[i].stem}\nMAE={err.mean():.4f}", fontsize=8)
        axes[col].axis("off")
    fig.colorbar(im, ax=axes, shrink=0.8,
                 label="|FP32-INT8| on normalised [0,1] maps")
    fig.suptitle("INT8 dynamic drift vs FP32 baseline (not ground-truth error)")
    fig.savefig(FIGURES / "error_heatmaps.svg", bbox_inches="tight")
    plt.close(fig)

def temporal_curve():
    t = json.loads((RESULTS / "temporal_ablation.json").read_text())
    if t.get("status") != "ok":
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.text(0.5, 0.5, "Temporal ablation not run:\n" + t.get("reason", ""),
                ha="center", va="center"); ax.axis("off")
        fig.savefig(FIGURES / "temporal_flicker_curve.svg"); plt.close(fig)
        return t
    alphas = [0.2, 0.4, 0.6, 0.8, 1.0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.4))
    for kind, label in [("ema", "EMA"), ("adaptive_ema", "Adaptive EMA")]:
        fl = [t["results"][f"{kind}_alpha_{a}"]["flicker_l1"] for a in alphas]
        lag = [t["results"][f"{kind}_alpha_{a}"]["mae_vs_raw_lag_proxy"]
               for a in alphas]
        ax1.plot(alphas, fl, marker="o", label=label)
        ax2.plot(alphas, lag, marker="o", label=label)
    ax1.set_xlabel("alpha"); ax1.set_ylabel("Flicker L1 (lower = smoother)")
    ax1.set_title("Flicker vs alpha"); ax1.grid(alpha=0.3); ax1.legend()
    ax2.set_xlabel("alpha"); ax2.set_ylabel("MAE vs raw (lag proxy)")
    ax2.set_title("Lag vs alpha"); ax2.grid(alpha=0.3); ax2.legend()
    fig.suptitle(f"Temporal smoothing, {t['n_frames']} frames @ {t['input_size']}px")
    fig.tight_layout()
    fig.savefig(FIGURES / "temporal_flicker_curve.svg"); plt.close(fig)
    return t

def assets(paths, get, n_scenes=8):
    ASSETS.mkdir(parents=True, exist_ok=True)
    fp32, int8 = get("onnx_fp32_392"), get("onnx_int8_dynamic_392")
    manifest = {"note": "SVG wrappers embedding base64 WebP (text-only repo). "
                        "Depth = relative inverse depth; gray asset is "
                        "normalised [0,1] for canvas colourising.",
                "scenes": [], "temporal": []}
    for i in SCENE_IDX[:n_scenes]:
        rgb = load_rgb(paths[i], PRIMARY)
        gray = np.repeat((fp32[i] * 255).astype(np.uint8)[..., None], 3, 2)
        err = np.abs(fp32[i] - int8[i]) if int8 else np.zeros_like(fp32[i])
        hazard, hinfo = hazard_overlay(rgb, fp32[i])
        items = {
            "rgb": rgb, "depth_fp32_gray": gray,
            "depth_fp32_inferno": inferno_rgb(fp32[i]),
            "depth_int8_inferno": inferno_rgb(int8[i]) if int8 else gray,
            "error_fp32_int8": inferno_rgb(err / max(err.max(), 1e-9)),
            "hazard_overlay": hazard,
        }
        scene = {"id": paths[i].stem, "assets": {}, "hazard": hinfo,
                 "error_mae": float(err.mean()), "error_max": float(err.max())}
        for kind, img in items.items():
            name = f"{paths[i].stem}_{kind}.svg"
            (ASSETS / name).write_text(svg_wrap_image(img, quality=80, max_w=512))
            scene["assets"][kind] = name
        manifest["scenes"].append(scene)
    # temporal composites every 4th frame: Raw | EMA(0.4) | Adaptive(0.4)
    cache = MODELS / "temporal_cache.npz"
    vframes = sorted(VIDEO_FRAMES.glob("*.jpg"))
    if cache.exists() and vframes:
        z = np.load(cache)
        n = len(vframes)
        for i in range(0, n, 4):
            panels = [inferno_rgb(z[f"{k}_{i}"]) for k in ("raw", "ema", "adaptive")]
            # label bars
            labelled = []
            for p in panels:
                bar = np.zeros((18, p.shape[1], 3), dtype=np.uint8)
                labelled.append(np.vstack([bar, p]))
            comp = np.hstack(labelled)
            name = f"temporal_{i:03d}.svg"
            (ASSETS / name).write_text(svg_wrap_image(comp, quality=78, max_w=640))
            manifest["temporal"].append(
                {"frame_index": i, "file": name,
                 "layout": "Raw | EMA alpha=0.4 | Adaptive EMA alpha=0.4 "
                           "(black label bar on top of each panel)"})
    manifest["total_asset_bytes"] = sum(
        p.stat().st_size for p in ASSETS.glob("*.svg"))
    manifest["asset_count"] = len(list(ASSETS.glob("*.svg")))
    write_json(ASSETS / "manifest.json", manifest)
    return manifest

def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    bench = json.loads((RESULTS / "benchmarks.json").read_text())
    paths, get = load_cache()
    pareto(bench); qualitative(paths, get); error_heatmaps(paths, get)
    temporal_curve()
    m = assets(paths, get)
    print("figures:", sorted(p.name for p in FIGURES.glob("*.svg")))
    print("assets:", m["asset_count"], "bytes:", m["total_asset_bytes"])

if __name__ == "__main__":
    main()
