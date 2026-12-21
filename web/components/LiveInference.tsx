"use client";
import { useRef, useState } from "react";
import { lut } from "@/lib/colormap";

// Verified 2026-12-21 via HF API: onnx-community/depth-anything-v2-small
// (200, pipeline_tag=depth-estimation, library=transformers.js, license=apache-2.0,
//  onnx/model*.onnx siblings). Loaded only on explicit click via dynamic import.
const MODEL_ID = "onnx-community/depth-anything-v2-small";

export default function LiveInference() {
  const [status, setStatus] = useState("Model not loaded. Nothing is downloaded until you click below.");
  const [busy, setBusy] = useState(false);
  const pipeRef = useRef<unknown>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [preview, setPreview] = useState<string | null>(null);

  async function load() {
    setBusy(true); setStatus(`Downloading ${MODEL_ID} (first load only)…`);
    try {
      // Pinned CDN ESM build, loaded only on click: keeps the repo/Vercel bundle
      // lean and avoids bundling onnxruntime. Model id verified via HF API (above).
      const spec = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/+esm";
      const { pipeline } = await import(/* webpackIgnore: true */ spec);
      pipeRef.current = await pipeline("depth-estimation", MODEL_ID);
      setStatus("Model ready. Upload an image to estimate relative inverse depth.");
    } catch (e) {
      setStatus(`Could not load in-browser model (${e instanceof Error ? e.message : String(e)}). ` +
        "Use the Qualitative Explorer above, or run the Python pipeline from the repository.");
    } finally { setBusy(false); }
  }

  async function run(file: File) {
    const url = URL.createObjectURL(file); setPreview(url);
    if (!pipeRef.current) { setStatus("Load the model first."); return; }
    setBusy(true); setStatus("Running inference in your browser…");
    try {
      const pipe = pipeRef.current as (u: string) => Promise<{ depth: {
        width: number; height: number; data: Uint8ClampedArray | Uint8Array; channels?: number } }>;
      const out = await pipe(url);
      const { width, height, data } = out.depth;
      const canvas = canvasRef.current; if (!canvas) return;
      canvas.width = width; canvas.height = height;
      const ctx = canvas.getContext("2d"); if (!ctx) return;
      const img = ctx.createImageData(width, height), L = lut("inferno");
      const ch = out.depth.channels ?? (data.length / (width * height));
      for (let p = 0; p < width * height; p++) {
        const g = data[p * ch];
        img.data[p * 4] = L[g * 3]; img.data[p * 4 + 1] = L[g * 3 + 1];
        img.data[p * 4 + 2] = L[g * 3 + 2]; img.data[p * 4 + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
      setStatus("Done — relative inverse depth (inferno). Not metric distance.");
    } catch (e) {
      setStatus(`Inference failed (${e instanceof Error ? e.message : String(e)}). ` +
        "The gallery and repository scripts remain the reference results.");
    } finally { setBusy(false); }
  }

  return (
    <div className="border border-slate-300 bg-white p-5">
      <p className="text-sm text-slate-600">
        Optional: run <span className="mono">{MODEL_ID}</span> (Apache-2.0) entirely in your
        browser via Transformers.js. Weights download only after you click — never on page load —
        and your image never leaves this device.
      </p>
      <div className="flex flex-wrap gap-3 items-center mt-4">
        <button onClick={load} disabled={busy}
          className="sans text-sm px-4 py-2 bg-teal-700 text-white disabled:opacity-50">
          Load Model in Browser
        </button>
        <label className="sans text-sm px-4 py-2 border border-slate-300 cursor-pointer hover:bg-slate-100">
          Upload image
          <input type="file" accept="image/*" className="hidden"
            onChange={(e) => { const f = e.target.files?.[0]; if (f) run(f); }} />
        </label>
      </div>
      <p className="sans text-xs text-slate-500 mt-3" role="status">{status}</p>
      <div className="grid sm:grid-cols-2 gap-3 mt-3">
        {preview && // eslint-disable-next-line @next/next/no-img-element
          <img src={preview} alt="Uploaded input" className="w-full border border-slate-200" />}
        <canvas ref={canvasRef} className="w-full border border-slate-200 bg-slate-50" />
      </div>
    </div>
  );
}
