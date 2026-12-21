"use client";
import { useEffect, useRef, useState } from "react";
import type { Scene } from "@/lib/types";
import { colorizeCanvas, type ColormapName } from "@/lib/colormap";

const MODES = [
  { key: "depth_fp32", label: "FP32 Depth" },
  { key: "depth_int8", label: "INT8 Depth" },
  { key: "error", label: "|FP32 − INT8| Error" },
] as const;
type Mode = typeof MODES[number]["key"];
const MAPS: ColormapName[] = ["inferno", "turbo", "viridis", "grayscale"];
const btn = "sans text-xs px-3 py-1.5 border border-slate-300 bg-white hover:bg-slate-100";
const btnOn = "sans text-xs px-3 py-1.5 border border-teal-700 bg-teal-700 text-white";

export default function Explorer({ scenes }: { scenes: Scene[] }) {
  const [idx, setIdx] = useState(0);
  const [mode, setMode] = useState<Mode>("depth_fp32");
  const [cmap, setCmap] = useState<ColormapName>("inferno");
  const [split, setSplit] = useState(50);
  const [hazard, setHazard] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const scene = scenes[idx];
  const src = scene?.[mode];

  useEffect(() => {
    setErr(null);
    if (!src || !canvasRef.current) return;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (canvasRef.current)
        colorizeCanvas(canvasRef.current, img, img.naturalWidth || 640, img.naturalHeight || 480, cmap);
    };
    img.onerror = () => setErr(`Asset not available yet: ${src}`);
    img.src = src;
  }, [src, cmap]);

  if (!scenes.length)
    return (
      <div className="border border-dashed border-slate-400 bg-white p-8 text-center">
        <p className="sans font-semibold">Qualitative scenes pending ML run</p>
        <p className="text-sm text-slate-600 mt-2">
          No scenes in <span className="mono">data/manifest.json</span> yet. Once the coordinator
          syncs <span className="mono">results/</span>, 6–8 scenes will appear here with a draggable
          RGB / depth split, FP32–INT8 error heatmap, hazard ROI and colormap controls. No placeholder
          imagery is presented as a result.
        </p>
        <div className="grid grid-cols-4 gap-2 mt-6" aria-hidden>
          {Array.from({ length: 8 }).map((_, i) => (
            <div key={i} className="aspect-[4/3] bg-slate-100 border border-slate-200 flex items-center justify-center mono text-xs text-slate-400">
              scene {i + 1} · pending
            </div>
          ))}
        </div>
      </div>
    );

  const drag = (clientX: number) => {
    const r = boxRef.current?.getBoundingClientRect();
    if (r) setSplit(Math.min(100, Math.max(0, ((clientX - r.left) / r.width) * 100)));
  };
  const roi = scene.hazard_roi;

  return (
    <div>
      <div className="flex flex-wrap gap-2 mb-3">
        {scenes.map((s, i) => (
          <button key={s.id} onClick={() => setIdx(i)} className={i === idx ? btnOn : btn}>
            {s.title || s.id}
          </button>
        ))}
      </div>
      <div className="flex flex-wrap gap-2 mb-3 items-center">
        {MODES.map((m) => (
          <button key={m.key} onClick={() => setMode(m.key)} className={mode === m.key ? btnOn : btn}>{m.label}</button>
        ))}
        <span className="sans text-xs text-slate-500 ml-2">Colormap</span>
        {MAPS.map((m) => (
          <button key={m} onClick={() => setCmap(m)} className={cmap === m ? btnOn : btn}>{m}</button>
        ))}
        <label className="sans text-xs flex items-center gap-1 ml-2">
          <input type="checkbox" checked={hazard} onChange={(e) => setHazard(e.target.checked)} />
          Hazard ROI (relative near-field)
        </label>
      </div>

      <div
        ref={boxRef}
        className="relative w-full aspect-[4/3] bg-slate-900 overflow-hidden select-none touch-none cursor-ew-resize"
        onPointerDown={(e) => { (e.target as HTMLElement).setPointerCapture?.(e.pointerId); drag(e.clientX); }}
        onPointerMove={(e) => { if (e.buttons) drag(e.clientX); }}
      >
        <canvas ref={canvasRef} className="absolute inset-0 w-full h-full object-cover" />
        {scene.rgb && (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={scene.rgb} alt={scene.title || scene.id}
            className="absolute inset-0 w-full h-full object-cover pointer-events-none"
            style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}
            onError={() => setErr(`RGB asset not available yet: ${scene.rgb}`)} />
        )}
        {hazard && roi && (
          <div className="absolute border-2 border-red-500 pointer-events-none"
            style={{ left: `${roi.x * 100}%`, top: `${roi.y * 100}%`, width: `${roi.w * 100}%`, height: `${roi.h * 100}%` }}>
            <span className="sans absolute -top-6 left-0 bg-red-600 text-white text-[10px] px-1.5 py-0.5">
              {roi.label || "near-field (relative)"}
            </span>
          </div>
        )}
        <div className="absolute top-0 bottom-0 w-0.5 bg-white shadow" style={{ left: `${split}%` }} />
        <span className="sans absolute top-2 left-2 bg-black/60 text-white text-[10px] px-2 py-1">RGB</span>
        <span className="sans absolute top-2 right-2 bg-black/60 text-white text-[10px] px-2 py-1">
          {MODES.find((m) => m.key === mode)?.label} · {cmap}
        </span>
        {err && (
          <div className="absolute inset-x-0 bottom-0 bg-amber-100 text-amber-900 sans text-xs px-3 py-2">{err}</div>
        )}
      </div>
      <input aria-label="Before after split" type="range" min={0} max={100} value={split}
        onChange={(e) => setSplit(Number(e.target.value))} className="w-full mt-2" />
      {scene.description && <p className="text-sm text-slate-600 mt-1">{scene.description}</p>}
      <p className="sans text-xs text-slate-500 mt-1">
        Depth is affine-invariant <em>relative inverse depth</em> (brighter = nearer in the
        normalized map), not metric metres. Hazard ROI is a relative near-field heuristic.
      </p>
    </div>
  );
}
