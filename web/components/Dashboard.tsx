import type { Variant } from "@/lib/types";
import { fmt } from "@/lib/types";

function PendingChart({ title, x, y }: { title: string; x: string; y: string }) {
  return (
    <figure className="border border-slate-300 bg-white p-4">
      <figcaption className="sans text-sm font-semibold mb-2">{title}</figcaption>
      <svg viewBox="0 0 420 260" className="w-full" role="img" aria-label={title}>
        <line x1="55" y1="15" x2="55" y2="220" stroke="#64748b" />
        <line x1="55" y1="220" x2="405" y2="220" stroke="#64748b" />
        {[0, 1, 2, 3].map((i) => (
          <line key={i} x1="55" x2="405" y1={220 - i * 65} y2={220 - i * 65} stroke="#e2e8f0" />
        ))}
        <text x="230" y="248" textAnchor="middle" fontSize="11" fill="#475569">{x}</text>
        <text x="16" y="120" textAnchor="middle" fontSize="11" fill="#475569" transform="rotate(-90 16 120)">{y}</text>
        <text x="230" y="115" textAnchor="middle" fontSize="13" fill="#94a3b8">Pending ML run — no data plotted</text>
      </svg>
    </figure>
  );
}

function Pareto({ variants }: { variants: Variant[] }) {
  const pts = variants.filter((v) => v.size_mb != null && v.latency_ms?.mean != null);
  if (!pts.length) return <PendingChart title="Figure 1 · Model size vs latency (Pareto)" x="Model size (MB)" y="Mean latency (ms)" />;
  const xs = pts.map((v) => v.size_mb!), ys = pts.map((v) => v.latency_ms!.mean!);
  const x0 = Math.min(...xs) * 0.9, x1 = Math.max(...xs) * 1.1, y0 = 0, y1 = Math.max(...ys) * 1.15;
  const X = (v: number) => 55 + ((v - x0) / (x1 - x0 || 1)) * 350;
  const Y = (v: number) => 220 - ((v - y0) / (y1 - y0 || 1)) * 205;
  return (
    <figure className="border border-slate-300 bg-white p-4">
      <figcaption className="sans text-sm font-semibold mb-2">Figure 1 · Model size vs latency (Pareto)</figcaption>
      <svg viewBox="0 0 420 260" className="w-full" role="img">
        <line x1="55" y1="15" x2="55" y2="220" stroke="#64748b" />
        <line x1="55" y1="220" x2="405" y2="220" stroke="#64748b" />
        <text x="55" y="238" fontSize="10" fill="#475569">{fmt(x0, 1)}</text>
        <text x="405" y="238" fontSize="10" textAnchor="end" fill="#475569">{fmt(x1, 1)}</text>
        <text x="48" y="20" fontSize="10" textAnchor="end" fill="#475569">{fmt(y1, 0)}</text>
        <text x="230" y="255" textAnchor="middle" fontSize="11" fill="#475569">Model size (MB)</text>
        <text x="16" y="120" textAnchor="middle" fontSize="11" fill="#475569" transform="rotate(-90 16 120)">Mean latency (ms)</text>
        {pts.map((v) => {
          const cx = X(v.size_mb!), cy = Y(v.latency_ms!.mean!);
          const right = cx > 300;
          const dy = v.id.includes("pytorch") ? -10 : v.id.includes("litert") ? 16 : 4;
          const short = v.label.replace("ONNX ", "").replace("PyTorch ", "PyTorch ");
          return (
            <g key={v.id}>
              <circle cx={cx} cy={cy} r="6" fill="#0f766e" />
              <text x={right ? cx - 9 : cx + 9} y={cy + dy} fontSize="11" textAnchor={right ? "end" : "start"}>{short}</text>
            </g>
          );
        })}
      </svg>
    </figure>
  );
}

function Fidelity({ variants }: { variants: Variant[] }) {
  const pts = variants.filter((v) => v.fidelity?.ssim != null || v.fidelity?.sobel_corr != null);
  if (!pts.length) return <PendingChart title="Figure 2 · Compression fidelity vs FP32 teacher" x="Variant" y="SSIM / Sobel correlation (0–1)" />;
  const bw = Math.min(42, 320 / (pts.length * 2));
  return (
    <figure className="border border-slate-300 bg-white p-4">
      <figcaption className="sans text-sm font-semibold mb-2">Figure 2 · Compression fidelity vs FP32 teacher</figcaption>
      <div className="sans text-xs flex gap-4 mb-1">
        <span><span className="inline-block w-2.5 h-2.5 mr-1" style={{ background: "#0f766e" }} />SSIM</span>
        <span><span className="inline-block w-2.5 h-2.5 mr-1" style={{ background: "#334155" }} />Sobel corr.</span>
      </div>
      <svg viewBox="0 0 420 300" className="w-full" role="img">
        <line x1="55" y1="15" x2="55" y2="220" stroke="#64748b" />
        <line x1="55" y1="220" x2="405" y2="220" stroke="#64748b" />
        {[0, 0.5, 1].map((t) => (
          <g key={t}>
            <line x1="55" x2="405" y1={220 - t * 205} y2={220 - t * 205} stroke="#e2e8f0" />
            <text x="48" y={224 - t * 205} fontSize="10" textAnchor="end" fill="#475569">{t.toFixed(1)}</text>
          </g>
        ))}
        {pts.map((v, i) => {
          const gx = 70 + i * (340 / pts.length);
          return (
            <g key={v.id}>
              {v.fidelity?.ssim != null && <rect x={gx} y={220 - v.fidelity.ssim * 205} width={bw} height={v.fidelity.ssim * 205} fill="#0f766e" />}
              {v.fidelity?.sobel_corr != null && <rect x={gx + bw + 3} y={220 - v.fidelity.sobel_corr * 205} width={bw} height={v.fidelity.sobel_corr * 205} fill="#334155" />}
              <text x={gx + bw} y="232" fontSize="10" textAnchor="end" transform={`rotate(-32 ${gx + bw} 232)`}>{v.label}</text>
            </g>
          );
        })}
        <text x="230" y="294" textAnchor="middle" fontSize="11" fill="#475569">Variant (drift vs FP32, not LiDAR truth)</text>
      </svg>
    </figure>
  );
}

export default function Dashboard({ variants }: { variants: Variant[] }) {
  return (
    <div>
      <div className="overflow-x-auto border border-slate-300 bg-white">
        <table className="mono text-[13px] w-full">
          <thead><tr>
            {["Variant","Format","Size (MB)","Compression","Mean (ms)","p50 (ms)","p95 (ms)","FPS","MAE","RMSE","SSIM","Sobel corr.","Spearman","Snapdragon 695"].map((h) => <th key={h}>{h}</th>)}
          </tr></thead>
          <tbody>
            {variants.length === 0 && (
              <tr><td colSpan={14} className="sans text-center py-8 text-slate-500">
                Pending ML run — no benchmark numbers yet. This table is populated only from
                <span className="mono"> data/benchmarks.json</span>; nothing is estimated or fabricated.
              </td></tr>
            )}
            {variants.map((v) => (
              <tr key={v.id}>
                <td className="sans font-medium">{v.label}{v.precision ? ` (${v.precision})` : ""}</td>
                <td>{v.format ?? "—"}</td><td>{fmt(v.size_mb)}</td>
                <td>{v.compression_ratio != null ? `${fmt(v.compression_ratio)}×` : "—"}</td>
                <td>{fmt(v.latency_ms?.mean, 1)}</td><td>{fmt(v.latency_ms?.p50, 1)}</td>
                <td>{fmt(v.latency_ms?.p95, 1)}</td><td>{fmt(v.fps, 1)}</td>
                <td>{fmt(v.fidelity?.mae, 4)}</td><td>{fmt(v.fidelity?.rmse, 4)}</td>
                <td>{fmt(v.fidelity?.ssim, 4)}</td><td>{fmt(v.fidelity?.sobel_corr, 4)}</td>
                <td>{fmt(v.fidelity?.spearman, 4)}</td>
                <td className="sans text-amber-700">Pending on-device run</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="sans text-xs text-slate-500 mt-2">
        Fidelity metrics measure drift of each compressed variant against the FP32 teacher on the
        same inputs — they are not accuracy against LiDAR or metric ground truth.
      </p>
      <div className="grid md:grid-cols-2 gap-4 mt-5">
        <Pareto variants={variants} /><Fidelity variants={variants} />
      </div>
    </div>
  );
}
