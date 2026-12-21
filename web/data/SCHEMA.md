# EdgeDepth web data schema

All displayed numbers MUST come from these files. Coordinator syncs `../results/*.json`
into `web/data/` (see `scripts/sync-results.mjs`) and assets into `web/public/assets/`.
Use `null` / empty arrays while pending; never invent values. Set `"status":"complete"`
when real. Asset paths are web-absolute, e.g. `"/assets/scene01_rgb.svg"`. Depth/error
assets are grayscale normalized-depth images (`.svg` wrapping base64 WebP is fine; the
explorer loads them via `Image` and colorizes on canvas).

## benchmarks.json
```json
{ "status":"pending-ml-run|complete", "generated_at":"ISO-8601|null",
  "model":{"name":"Depth-Anything-V2-Small","license":"Apache-2.0",
           "output":"affine-invariant relative inverse depth"},
  "variants":[{
    "id":"fp32","label":"FP32 (teacher)","format":"ONNX","precision":"FP32",
    "size_mb":0.0,"compression_ratio":1.0,
    "latency_ms":{"mean":0.0,"std":0.0,"p50":0.0,"p95":0.0},"fps":0.0,
    "fidelity":{"mae":0.0,"rmse":0.0,"absrel":0.0,"pearson":0.0,
                "spearman":0.0,"ssim":0.0,"sobel_corr":0.0}
  }] }
```
Fidelity = drift vs FP32 teacher (not LiDAR ground truth). Any numeric may be `null`.

## hardware_info.json
```json
{ "status":"pending-ml-run|complete","cpu":"exact string","cores":4,"ram_gb":7.8,
  "os":"...","python":"3.x","packages":{"onnxruntime":"x.y.z","numpy":"x.y.z"},
  "snapdragon_695":{"device":"Snapdragon 695","status":"Pending on-device run",
                    "latency_ms":null,"fps":null} }
```

## temporal_ablation.json
```json
{ "status":"pending-ml-run|complete",
  "alphas":[{"alpha":0.5,"method":"ema|adaptive_ema","flicker_l1":0.0,
             "mae_vs_raw":0.0,"temporal_ssim":0.0}] }
```

## manifest.json
```json
{ "status":"pending-ml-run|complete",
  "scenes":[{"id":"scene01","title":"...","description":"...",
    "rgb":"/assets/scene01_rgb.svg","depth_fp32":"/assets/scene01_fp32.svg",
    "depth_int8":"/assets/scene01_int8.svg","error":"/assets/scene01_error.svg",
    "hazard_roi":{"x":0.1,"y":0.2,"w":0.3,"h":0.4,"label":"near-field (relative)"}}],
  "temporal":{"fps":10,"frames":[{"index":0,"rgb":"/assets/t000_rgb.svg",
    "raw":"/assets/t000_raw.svg","ema":"/assets/t000_ema.svg",
    "adaptive":"/assets/t000_adaptive.svg"}]} }
```
`hazard_roi` coordinates are normalized 0–1 (relative near-field heuristic, not metric).
