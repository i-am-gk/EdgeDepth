"use client";
import { useEffect, useState } from "react";
import type { TemporalFrame } from "@/lib/types";
import { fmt } from "@/lib/types";

export interface AlphaRow { alpha: number; method: string; flicker_l1?: number | null;
  mae_vs_raw?: number | null; temporal_ssim?: number | null; }

function Chart({ rows }: { rows: AlphaRow[] }) {
  const pts = rows.filter((r) => r.flicker_l1 != null && r.mae_vs_raw != null);
  if (!pts.length)
    return (
      <figure className="border border-slate-300 bg-white p-4">
        <figcaption className="sans text-sm font-semibold mb-2">Flicker vs lag (α ablation)</figcaption>
        <svg viewBox="0 0 420 240" className="w-full" role="img">
          <line x1="55" y1="15" x2="55" y2="200" stroke="#64748b" />
          <line x1="55" y1="200" x2="405" y2="200" stroke="#64748b" />
          <text x="230" y="228" textAnchor="middle" fontSize="11" fill="#475569">MAE vs raw (lag / drift)</text>
          <text x="16" y="110" textAnchor="middle" fontSize="11" fill="#475569" transform="rotate(-90 16 110)">Flicker L1</text>
          <text x="230" y="105" textAnchor="middle" fontSize="13" fill="#94a3b8">Pending ML run — no data plotted</text>
        </svg>
      </figure>
    );
  const xs = pts.map((r) => r.mae_vs_raw!), ys = pts.map((r) => r.flicker_l1!);
  const x1 = Math.max(...xs) * 1.15 || 1, y1 = Math.max(...ys) * 1.15 || 1;
  const X = (v: number) => 55 + (v / x1) * 340, Y = (v: number) => 200 - (v / y1) * 180;
  const methods = [...new Set(pts.map((r) => r.method))];
  const colors: Record<string, string> = { ema: "#0f766e", adaptive_ema: "#b45309" };
  return (
    <figure className="border border-slate-300 bg-white p-4">
      <figcaption className="sans text-sm font-semibold mb-2">Flicker vs lag (α ablation)</figcaption>
      <svg viewBox="0 0 420 240" className="w-full" role="img">
        <line x1="55" y1="15" x2="55" y2="200" stroke="#64748b" />
        <line x1="55" y1="200" x2="405" y2="200" stroke="#64748b" />
        <text x="230" y="228" textAnchor="middle" fontSize="11" fill="#475569">MAE vs raw (lag / drift) →</text>
        <text x="16" y="110" textAnchor="middle" fontSize="11" fill="#475569" transform="rotate(-90 16 110)">Flicker L1</text>
        {methods.map((m) => {
          const line = pts.filter((r) => r.method === m).sort((a, b) => a.alpha - b.alpha);
          return (
            <g key={m}>
              <polyline fill="none" stroke={colors[m] || "#334155"} strokeWidth="2"
                points={line.map((r) => `${X(r.mae_vs_raw!)},${Y(r.flicker_l1!)}`).join(" ")} />
              {line.map((r) => (
                <g key={`${m}-${r.alpha}`}>
                  <circle cx={X(r.mae_vs_raw!)} cy={Y(r.flicker_l1!)} r="4.5" fill={colors[m] || "#334155"} />
                  <text x={X(r.mae_vs_raw!) + 7} y={Y(r.flicker_l1!) - 6} fontSize="10">α={r.alpha}</text>
                </g>
              ))}
            </g>
          );
        })}
        {methods.map((m, i) => (
          <g key={m}><rect x={250 + i * 85} y="16" width="10" height="10" fill={colors[m] || "#334155"} />
          <text x={264 + i * 85} y="25" fontSize="10">{m}</text></g>
        ))}
      </svg>
      <div className="overflow-x-auto mt-2">
        <table className="mono text-xs w-full"><thead><tr>
          <th>Method</th><th>α</th><th>Flicker L1</th><th>MAE vs raw</th><th>Temporal SSIM</th>
        </tr></thead><tbody>
          {rows.map((r, i) => (
            <tr key={i}><td className="sans">{r.method}</td><td>{r.alpha}</td>
              <td>{fmt(r.flicker_l1, 4)}</td><td>{fmt(r.mae_vs_raw, 4)}</td><td>{fmt(r.temporal_ssim, 4)}</td></tr>
          ))}
        </tbody></table>
      </div>
    </figure>
  );
}

export default function Temporal({ frames, rows }: { frames: TemporalFrame[]; rows: AlphaRow[] }) {
  const [i, setI] = useState(0);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing || frames.length < 2) return;
    const t = setInterval(() => setI((v) => (v + 1) % frames.length), 200);
    return () => clearInterval(t);
  }, [playing, frames.length]);
  const f = frames[Math.min(i, Math.max(0, frames.length - 1))];
  const panels: [string, string | undefined][] = f
    ? [["Raw", f.raw], ["EMA", f.ema], ["Adaptive EMA", f.adaptive]] : [];
  return (
    <div className="grid lg:grid-cols-2 gap-5 items-start">
      <div className="border border-slate-300 bg-white p-4">
        <h3 className="sans text-sm font-semibold mb-3">Frame sequence — Raw vs EMA vs Adaptive EMA</h3>
        {frames.length === 0 ? (
          <div className="aspect-[16/9] bg-slate-100 border border-dashed border-slate-300 flex items-center justify-center text-center px-6">
            <p className="sans text-sm text-slate-500">
              Temporal frames pending ML run. The player (play / pause / scrub) activates when
              <span className="mono"> manifest.json → temporal.frames</span> is synced.
            </p>
          </div>
        ) : (
          <>
            {f.composite ? (
              <figure>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={f.composite} alt={`Raw vs EMA vs Adaptive EMA, frame ${f.index}`}
                  className="w-full bg-slate-900" />
                <figcaption className="sans text-xs text-center mt-1">
                  Raw | EMA α=0.4 | Adaptive EMA α=0.4 (relative inverse depth, Inferno)
                </figcaption>
              </figure>
            ) : (
            <div className="grid grid-cols-3 gap-2">
              {panels.map(([label, src]) => (
                <figure key={label}>
                  {src
                    // eslint-disable-next-line @next/next/no-img-element
                    ? <img src={src} alt={`${label} frame ${f.index}`} className="w-full aspect-[4/3] object-cover bg-slate-900" />
                    : <div className="w-full aspect-[4/3] bg-slate-200 flex items-center justify-center sans text-xs text-slate-500">missing</div>}
                  <figcaption className="sans text-xs text-center mt-1">{label}</figcaption>
                </figure>
              ))}
            </div>
            )}
            <div className="flex items-center gap-3 mt-3">
              <button onClick={() => setPlaying(!playing)}
                className="sans text-xs px-3 py-1.5 bg-teal-700 text-white">{playing ? "Pause" : "Play"}</button>
              <input aria-label="Scrub frames" type="range" min={0} max={frames.length - 1} value={i}
                onChange={(e) => { setPlaying(false); setI(Number(e.target.value)); }} className="flex-1" />
              <span className="mono text-xs">frame {f.index} / {frames[frames.length - 1].index}</span>
            </div>
          </>
        )}
        <p className="text-sm text-slate-600 mt-3">
          <span className="eq">α</span> is the EMA update weight: larger <span className="eq">α</span> trusts
          the newest frame (less lag, more flicker); smaller <span className="eq">α</span> smooths more
          (less flicker, more lag). Adaptive EMA raises <span className="eq">α</span> where the scene
          changes, aiming for both.
        </p>
      </div>
      <Chart rows={rows} />
    </div>
  );
}
