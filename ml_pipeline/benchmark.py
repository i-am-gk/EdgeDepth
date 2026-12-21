"""Benchmark variants: latency, size, fidelity drift vs FP32 baseline.

Latency: batch 1, warmup >=5, timed >=30 runs at 392 (518: fewer, labelled).
Threads recorded and set explicitly (torch + ORT intra-op = 4, inter-op = 1).
Fidelity: per-image min-max normalised [0,1] maps over the full still-frame
test set, vs ONNX FP32 baseline (PyTorch FP32 also compared to that baseline
to expose export drift). Drift vs FP32 teacher/baseline, NOT LiDAR truth.
Peak RSS delta: resource.getrusage ru_maxrss before/after each variant block
(process high-water mark; labelled as such, may be 0 if an earlier variant
already raised the watermark).
"""
from __future__ import annotations
import json, resource, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import (MODEL_ID, MODELS, RESULTS, PRIMARY, SECONDARY, fidelity,
                    frame_paths, hardware_info, load_rgb, mean_metrics,
                    normalise01, preprocess, sha256, write_json)
import numpy as np

THREADS = 4

def stats(times_ms: list[float]) -> dict:
    a = np.array(times_ms)
    return {"runs": len(a), "mean_ms": float(a.mean()),
            "std_ms": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)),
            "min_ms": float(a.min()),
            "fps_from_mean": float(1000.0 / a.mean())}

def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

def ort_session(path: Path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = THREADS
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

def bench_ort(path: Path, size: int, warmup: int, runs: int, inputs):
    sess = ort_session(path)
    if "float16" in sess.get_inputs()[0].type:  # FP16 model I/O
        inputs = [x.astype(np.float16) for x in inputs]
    x = inputs[0]
    for _ in range(warmup):
        sess.run(None, {"pixel_values": x})
    before = rss_mb(); times = []
    for i in range(runs):
        xi = inputs[i % len(inputs)]
        t0 = time.perf_counter()
        sess.run(None, {"pixel_values": xi})
        times.append((time.perf_counter() - t0) * 1000)
    preds = [sess.run(None, {"pixel_values": xi})[0][0].astype(np.float32) for xi in inputs]
    return stats(times), preds, max(0.0, rss_mb() - before)

def main():
    import torch, onnxruntime, transformers
    torch.set_num_threads(THREADS)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    paths = frame_paths()
    assert paths, "no frames; run data/fetch_data.py first"
    inputs392 = [preprocess(load_rgb(p, PRIMARY)) for p in paths]
    hw = hardware_info({
        "torch": torch.__version__, "onnxruntime": onnxruntime.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "threads": {"torch": torch.get_num_threads(),
                    "ort_intra_op": THREADS, "ort_inter_op": 1},
        "batch": 1, "primary_input": f"{PRIMARY}x{PRIMARY}",
        "preprocessing": "squash resize to fixed square, /255, ImageNet "
                         "mean/std (HF preprocessor values)",
    })
    write_json(RESULTS / "hardware_info.json", hw)

    variants = []  # (name, kind, path, size, warmup, runs)
    variants.append(("pytorch_fp32_392", "torch", None, PRIMARY, 5, 30))
    for name, fname in [("onnx_fp32_392", f"depth_{PRIMARY}_fp32.onnx"),
                        ("onnx_fp16_392", f"depth_{PRIMARY}_fp16.onnx"),
                        ("onnx_int8_dynamic_392", f"depth_{PRIMARY}_int8_dyn.onnx"),
                        ("onnx_int8_static_qdq_392", f"depth_{PRIMARY}_int8_static.onnx")]:
        if (MODELS / fname).exists():
            variants.append((name, "ort", MODELS / fname, PRIMARY, 5, 30))
    if (MODELS / f"depth_{PRIMARY}.tflite").exists():
        variants.append(("litert_fp32_392", "tflite",
                         MODELS / f"depth_{PRIMARY}.tflite", PRIMARY, 5, 30))
    if (MODELS / f"depth_{SECONDARY}_fp32.onnx").exists():
        variants.append(("onnx_fp32_518", "ort",
                         MODELS / f"depth_{SECONDARY}_fp32.onnx",
                         SECONDARY, 3, 15))

    results, preds_by_name = {}, {}
    # baseline first so fidelity can reference it: run onnx_fp32 early
    order = sorted(variants, key=lambda v: 0 if v[0] == "onnx_fp32_392" else 1)
    for name, kind, path, size, warmup, runs in order:
        inputs = inputs392 if size == PRIMARY else \
            [preprocess(load_rgb(p, size)) for p in paths]
        if kind == "torch":
            from transformers import AutoModelForDepthEstimation
            model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).eval()
            with torch.no_grad():
                for _ in range(warmup):
                    model(pixel_values=torch.from_numpy(inputs[0]))
                before = rss_mb(); times = []
                for i in range(runs):
                    xi = torch.from_numpy(inputs[i % len(inputs)])
                    t0 = time.perf_counter()
                    model(pixel_values=xi)
                    times.append((time.perf_counter() - t0) * 1000)
                preds = [model(pixel_values=torch.from_numpy(xi))
                         .predicted_depth.numpy()[0] for xi in inputs]
            lat, rss_delta = stats(times), max(0.0, rss_mb() - before)
            # FP32 weights size from parameter count (4 bytes/param)
            n = sum(p.numel() for p in model.parameters())
            size_bytes, sha = n * 4, None
            del model
        elif kind == "tflite":
            from ai_edge_litert.interpreter import Interpreter
            interp = Interpreter(model_path=str(path), num_threads=THREADS)
            interp.allocate_tensors()
            inp = interp.get_input_details()[0]
            outd = interp.get_output_details()[0]
            def run(xi):
                interp.set_tensor(inp["index"], xi); interp.invoke()
                return interp.get_tensor(outd["index"])[0].copy()
            for _ in range(warmup):
                run(inputs[0])
            before = rss_mb(); times = []
            for i in range(runs):
                t0 = time.perf_counter(); run(inputs[i % len(inputs)])
                times.append((time.perf_counter() - t0) * 1000)
            preds = [run(xi) for xi in inputs]
            lat, rss_delta = stats(times), max(0.0, rss_mb() - before)
            size_bytes, sha = path.stat().st_size, sha256(path)
        else:
            lat, preds, rss_delta = bench_ort(path, size, warmup, runs, inputs)
            size_bytes, sha = path.stat().st_size, sha256(path)
        preds_by_name[name] = [normalise01(p) for p in preds]
        results[name] = {
            "input_size": size, "warmup_runs": warmup, "latency": lat,
            "file_bytes": int(size_bytes), "file_mb": round(size_bytes / 1e6, 3),
            "sha256": sha, "peak_rss_delta_mb_highwater": round(rss_delta, 1),
            "raw_output_range_frame0": [float(preds[0].min()), float(preds[0].max())],
        }
        print(name, lat, f"{size_bytes/1e6:.2f}MB")

    base_name = "onnx_fp32_392"
    base_mb = results[base_name]["file_mb"]
    for name, r in results.items():
        r["compression_ratio_vs_onnx_fp32"] = round(base_mb / r["file_mb"], 3) \
            if r["file_mb"] else None
        if name == base_name:
            r["fidelity_vs_onnx_fp32"] = "baseline (self)"
        elif r["input_size"] != PRIMARY:
            r["fidelity_vs_onnx_fp32"] = \
                "not computed: different input resolution (518 vs 392)"
        else:
            per = [fidelity(b, p) for b, p in
                   zip(preds_by_name[base_name], preds_by_name[name])]
            r["fidelity_vs_onnx_fp32"] = mean_metrics(per)
            r["fidelity_per_image"] = per

    out = {
        "model_id": MODEL_ID,
        "output_semantics": "affine-invariant relative inverse depth "
                            "(not metric metres); larger = nearer",
        "fidelity_baseline": base_name,
        "fidelity_definition": "drift vs FP32 baseline on per-image "
                               "min-max normalised [0,1] maps over "
                               f"{len(paths)} frames; not LiDAR ground truth. "
                               "AbsRel = mean(|p-r|/(r+0.1)). SSIM = global "
                               "single-window. Spearman on 20k-pixel subsample.",
        "test_frames": [p.name for p in paths],
        "hardware": hw,
        "snapdragon_695_6gb": "Pending on-device run",
        "variants": results,
    }
    write_json(RESULTS / "benchmarks.json", out)
    # cache normalised preds for figures/assets (npz, gitignored via models/? no:
    # keep in results/ but .npz is binary -> store under models/ cache)
    cache = MODELS / "pred_cache.npz"
    np.savez_compressed(cache, **{
        f"{name}_{i}": preds_by_name[name][i].astype(np.float32)
        for name in preds_by_name for i in range(len(paths))})
    print("wrote", RESULTS / "benchmarks.json", "cache", cache)

if __name__ == "__main__":
    main()
