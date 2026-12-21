"""Temporal smoothing ablation on the fetched video sequence.

Raw per-frame relative inverse depth (ONNX FP32, 392x392) vs:
- EMA:            S_t = a*D_t + (1-a)*S_{t-1}
- Adaptive EMA:   per-pixel alpha rises where |D_t - S_{t-1}| > tau
                  (a_eff = min(1, a + k*(|diff|-tau)), k=2, tau=0.05
                  on normalised maps), so genuine motion is followed
                  faster while static areas stay smoothed.
Alpha sweep [0.2,0.4,0.6,0.8,1.0] (1.0 = raw). Metrics per setting:
flicker L1 = mean_t mean|D_t - D_{t-1}|, MAE vs raw (lag proxy),
temporal SSIM = mean_t SSIM(D_t, D_{t-1}) (global SSIM, see common.py).
Maps normalised per frame to [0,1] before smoothing (documented;
per-frame normalisation itself can flicker — that is part of what is
measured, and a limitation stated in the output).
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import (MODELS, RESULTS, TEMPORAL, VIDEO_FRAMES, _ssim,
                    load_rgb, normalise01, preprocess, write_json)
import numpy as np

ALPHAS = [0.2, 0.4, 0.6, 0.8, 1.0]
TAU, K = 0.05, 2.0

def ema(raw, alpha):
    out, s = [], None
    for d in raw:
        s = d.copy() if s is None else alpha * d + (1 - alpha) * s
        out.append(s.copy())
    return out

def adaptive_ema(raw, alpha, tau=TAU, k=K):
    out, s = [], None
    for d in raw:
        if s is None:
            s = d.copy()
        else:
            diff = np.abs(d - s)
            a_eff = np.clip(alpha + k * np.maximum(diff - tau, 0), alpha, 1.0)
            s = a_eff * d + (1 - a_eff) * s
        out.append(s.copy())
    return out

def seq_metrics(seq, raw):
    flicker = float(np.mean([np.mean(np.abs(seq[t] - seq[t - 1]))
                             for t in range(1, len(seq))]))
    mae_raw = float(np.mean([np.mean(np.abs(seq[t] - raw[t]))
                             for t in range(len(seq))]))
    tssim = float(np.mean([_ssim(seq[t], seq[t - 1])
                           for t in range(1, len(seq))]))
    return {"flicker_l1": flicker, "mae_vs_raw_lag_proxy": mae_raw,
            "temporal_ssim_global": tssim}

def main():
    frames = sorted(VIDEO_FRAMES.glob("*.jpg"))
    source = "video_frames (Wikimedia Commons video, see data/DATA_SOURCES.md)"
    if len(frames) < 40:
        # Honest fallback: no usable video; do not fabricate a sequence.
        write_json(RESULTS / "temporal_ablation.json", {
            "status": "not_run",
            "reason": f"only {len(frames)} video frames available; "
                      "see data/data_manifest.json attempts",
            "snapdragon_695_6gb": "Pending on-device run"})
        print("temporal not run: insufficient video frames"); return
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(MODELS / f"depth_{TEMPORAL}_fp32.onnx"),
                                so, providers=["CPUExecutionProvider"])
    raw = []
    for p in frames:
        x = preprocess(load_rgb(p, TEMPORAL))
        raw.append(normalise01(sess.run(None, {"pixel_values": x})[0][0]))
    results = {"raw": seq_metrics(raw, raw)}
    seqs = {"raw": raw}
    for a in ALPHAS:
        e = ema(raw, a); seqs[f"ema_a{a}"] = e
        results[f"ema_alpha_{a}"] = seq_metrics(e, raw)
        ad = adaptive_ema(raw, a); seqs[f"adaptive_a{a}"] = ad
        results[f"adaptive_ema_alpha_{a}"] = seq_metrics(ad, raw)
    out = {
        "status": "ok", "frame_source": source, "n_frames": len(frames),
        "input_size": TEMPORAL, "model": f"depth_{TEMPORAL}_fp32.onnx",
        "normalisation": "per-frame min-max to [0,1] before smoothing "
                         "(limitation: normalisation jitter contributes "
                         "to flicker)",
        "adaptive_params": {"tau": TAU, "k": K,
                            "formula": "a_eff=clip(a+k*max(|D_t-S_prev|-tau,0),a,1)"},
        "metrics_definition": {
            "flicker_l1": "mean over t of mean|D_t-D_{t-1}| (lower=smoother)",
            "mae_vs_raw_lag_proxy": "mean |smoothed-raw| (lower=less lag)",
            "temporal_ssim_global": "mean SSIM(D_t,D_{t-1}) global (higher=smoother)"},
        "results": results,
        "snapdragon_695_6gb": "Pending on-device run",
    }
    write_json(RESULTS / "temporal_ablation.json", out)
    # cache chosen sequences for assets/figures (binary -> models/)
    chosen = {"raw": seqs["raw"], "ema": seqs["ema_a0.4"],
              "adaptive": seqs["adaptive_a0.4"]}
    np.savez_compressed(MODELS / "temporal_cache.npz", **{
        f"{k}_{i}": v[i].astype(np.float32)
        for k, v in chosen.items() for i in range(len(frames))})
    for k, v in results.items():
        print(k, {kk: round(vv, 5) for kk, vv in v.items()})

if __name__ == "__main__":
    main()
