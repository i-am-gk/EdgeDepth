// Transform ../results/*.json (ML pipeline output, source of truth) into the
// web schema in web/data/SCHEMA.md, and copy ../results/assets/* to
// web/public/assets/. Pure field mapping — no numbers are created here.
import { cpSync, existsSync, mkdirSync, readFileSync, writeFileSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
const web = join(dirname(fileURLToPath(import.meta.url)), "..");
const results = join(web, "..", "results");
mkdirSync(join(web, "data"), { recursive: true });
mkdirSync(join(web, "public", "assets"), { recursive: true });
if (!existsSync(results)) { console.error("No ../results directory — nothing synced."); process.exit(0); }
const read = (p) => JSON.parse(readFileSync(p, "utf8"));
const write = (name, data) => {
  writeFileSync(join(web, "data", name), JSON.stringify(data, null, 2) + "\n");
  console.log("synced", name);
};

const LABELS = {
  onnx_fp32_392: ["ONNX FP32 (baseline)", "ONNX", "FP32"],
  pytorch_fp32_392: ["PyTorch FP32", "PyTorch", "FP32"],
  onnx_fp16_392: ["ONNX FP16", "ONNX", "FP16"],
  onnx_int8_dynamic_392: ["ONNX INT8 dynamic", "ONNX", "INT8"],
  onnx_int8_static_qdq_392: ["ONNX INT8 static QDQ", "ONNX", "INT8"],
  litert_fp32_392: ["LiteRT FP32", "LiteRT", "FP32"],
  onnx_fp32_518: ["ONNX FP32 @518×518", "ONNX", "FP32"],
};
const ORDER = Object.keys(LABELS);

if (existsSync(join(results, "benchmarks.json"))) {
  const b = read(join(results, "benchmarks.json"));
  const variants = ORDER.filter((id) => b.variants?.[id]).map((id) => {
    const v = b.variants[id];
    const f = v.fidelity_vs_onnx_fp32;
    const [label, format, precision] = LABELS[id];
    return {
      id, label: `${label} · ${v.input_size}×${v.input_size}`, format, precision,
      size_mb: v.file_mb ?? null,
      compression_ratio: v.compression_ratio_vs_onnx_fp32 ?? null,
      latency_ms: { mean: v.latency.mean_ms, std: v.latency.std_ms,
                    p50: v.latency.p50_ms, p95: v.latency.p95_ms },
      fps: v.latency.fps_from_mean,
      fidelity: typeof f === "object" && f ? {
        mae: f.mae, rmse: f.rmse, absrel: f.absrel_offset0p1, pearson: f.pearson,
        spearman: f.spearman_subsample20k, ssim: f.ssim_global,
        sobel_corr: f.sobel_gradmag_pearson,
      } : null,
    };
  });
  write("benchmarks.json", {
    status: "complete", generated_at: b.hardware?.date_utc ?? null,
    model: { name: "Depth-Anything-V2-Small", license: "Apache-2.0",
             output: b.output_semantics },
    fidelity_definition: b.fidelity_definition, variants,
  });
} else console.warn("missing ../results/benchmarks.json — kept existing");

if (existsSync(join(results, "hardware_info.json"))) {
  const h = read(join(results, "hardware_info.json"));
  write("hardware_info.json", {
    status: "complete", cpu: h.cpu_model, cores: h.logical_cores,
    ram_gb: h.ram_gib_total, os: h.os, python: h.python,
    packages: { torch: h.torch, onnxruntime: h.onnxruntime,
                transformers: h.transformers, numpy: h.numpy },
    snapdragon_695: { device: "Snapdragon 695 (6 GB RAM)",
                      status: h.snapdragon_695_6gb, latency_ms: null, fps: null },
  });
} else console.warn("missing ../results/hardware_info.json — kept existing");

if (existsSync(join(results, "temporal_ablation.json"))) {
  const t = read(join(results, "temporal_ablation.json"));
  const alphas = Object.entries(t.results ?? {})
    .filter(([k]) => k !== "raw")
    .map(([k, v]) => {
      const m = k.match(/^(adaptive_ema|ema)_alpha_([\d.]+)$/);
      return m ? { alpha: Number(m[2]), method: m[1], flicker_l1: v.flicker_l1,
                   mae_vs_raw: v.mae_vs_raw_lag_proxy,
                   temporal_ssim: v.temporal_ssim_global } : null;
    }).filter(Boolean)
    .sort((a, b2) => a.method.localeCompare(b2.method) || a.alpha - b2.alpha);
  write("temporal_ablation.json", {
    status: "complete", n_frames: t.n_frames, input_size: t.input_size,
    raw: t.results?.raw ? { flicker_l1: t.results.raw.flicker_l1,
      temporal_ssim: t.results.raw.temporal_ssim_global } : null,
    alphas,
  });
} else console.warn("missing ../results/temporal_ablation.json — kept existing");

const manifestSrc = join(results, "assets", "manifest.json");
if (existsSync(manifestSrc)) {
  const m = read(manifestSrc);
  const title = (id) => id.replace(/^\d+_/, "").replaceAll("_", " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
  write("manifest.json", {
    status: "complete",
    scenes: (m.scenes ?? []).map((s) => ({
      id: s.id, title: title(s.id),
      description: `INT8-dynamic drift vs FP32 on this scene: MAE ${s.error_mae.toFixed(4)}, ` +
        `max ${s.error_max.toFixed(3)} (normalised relative inverse depth). ` +
        `Error map scaled by fixed vmax ${s.error_gray_vmax ?? 0.25}.`,
      rgb: `/assets/${s.assets.rgb}`,
      depth_fp32: `/assets/${s.assets.depth_fp32_gray}`,
      depth_int8: `/assets/${s.assets.depth_int8_gray ?? s.assets.depth_int8_inferno}`,
      error: `/assets/${s.assets.error_fp32_int8_gray ?? s.assets.error_fp32_int8}`,
      hazard_roi: { x: s.hazard.roi_x_frac[0], y: s.hazard.roi_y0_frac,
        w: s.hazard.roi_x_frac[1] - s.hazard.roi_x_frac[0],
        h: 1 - s.hazard.roi_y0_frac,
        label: `near-field ROI (relative, p${s.hazard.percentile})` },
    })),
    temporal: { fps: 5, frames: (m.temporal ?? []).map((t) => ({
      index: t.frame_index, composite: `/assets/${t.file}`,
    })) },
  });
} else console.warn("missing ../results/assets/manifest.json — kept existing");

const assets = join(results, "assets");
if (existsSync(assets)) {
  cpSync(assets, join(web, "public", "assets"), { recursive: true,
    filter: (src) => !src.endsWith("manifest.json") });
  console.log("synced assets:", readdirSync(assets).length, "entries");
} else console.warn("missing ../results/assets — no assets synced");
