import benchmarks from "@/data/benchmarks.json";
import hardware from "@/data/hardware_info.json";
import temporal from "@/data/temporal_ablation.json";
import manifest from "@/data/manifest.json";
import Explorer from "@/components/Explorer";
import Dashboard from "@/components/Dashboard";
import Temporal from "@/components/Temporal";
import LiveInference from "@/components/LiveInference";
import type { Scene, TemporalFrame, Variant } from "@/lib/types";

const variants = (benchmarks.variants ?? []) as Variant[];
const scenes = (manifest.scenes ?? []) as Scene[];
const frames = (manifest.temporal?.frames ?? []) as TemporalFrame[];
const alphas = temporal.alphas ?? [];
const hw = hardware as typeof hardware & { cpu: string | null; cores: number | null; ram_gb: number | null;
  os: string | null; python: string | null; packages: Record<string, string> };
const hwLabel = hw.cpu
  ? `${hw.cpu}${hw.cores ? ` · ${hw.cores} vCPU` : ""}${hw.ram_gb ? ` · ${hw.ram_gb} GiB RAM` : ""}`
  : "Sandbox CPU — exact hardware pending hardware_info.json";
const pill = "sans text-xs px-3 py-1.5 border border-slate-400 bg-white hover:bg-slate-900 hover:text-white transition-colors";
const h2 = "text-2xl font-bold border-b-2 border-slate-900 pb-2 mb-1";
const sub = "sans text-sm text-slate-600 mb-5";

function Section({ id, n, title, children }: { id: string; n: string; title: string; children: React.ReactNode }) {
  return (
    <section id={id} className="max-w-5xl mx-auto px-5 py-10">
      <p className="sans text-xs tracking-[0.2em] uppercase text-teal-700">{n}</p>
      <h2 className={h2}>{title}</h2>
      {children}
    </section>
  );
}

export default function Page() {
  return (
    <main>
      <header className="border-b border-slate-300 bg-white">
        <div className="max-w-5xl mx-auto px-5 py-14 text-center">
          <p className="sans text-xs tracking-[0.25em] uppercase text-teal-700">Benchmark Study · Monocular Depth · Model Compression</p>
          <h1 className="text-5xl md:text-6xl font-bold mt-3">EdgeDepth</h1>
          <p className="text-lg text-slate-700 mt-2">Mobile Monocular Depth &amp; Compression Benchmark</p>
          <p className="max-w-3xl mx-auto mt-5 text-[17px] leading-relaxed">
            <strong>Abstract —</strong> EdgeDepth benchmarks compressed variants of
            Depth-Anything-V2-Small for on-device relative-depth estimation, measuring model size,
            latency and fidelity drift against the FP32 teacher, together with temporal-smoothing
            strategies for flicker-free video depth.
          </p>
          <p className="sans mt-5 font-medium">Ghani Abdul Rehman Khan</p>
          <div className="flex flex-wrap justify-center gap-2 mt-6">
            <a className={pill} href="https://github.com/i-am-gk/EdgeDepth" target="_blank" rel="noreferrer">GitHub Repo</a>
            <a className={pill} href="#methodology">Methodology</a>
            <a className={pill} href="#explorer">Live Demo</a>
            <a className={pill} href="#benchmarks">Benchmarks</a>
          </div>
          <div className="flex flex-wrap justify-center gap-2 mt-4">
            <span className="sans text-xs px-3 py-1.5 bg-slate-900 text-white mono">{hwLabel}</span>
            <span className="sans text-xs px-3 py-1.5 bg-amber-100 border border-amber-400 text-amber-900">
              Snapdragon 695: Pending on-device run
            </span>
            {(benchmarks.status !== "complete") && (
              <span className="sans text-xs px-3 py-1.5 bg-white border border-dashed border-slate-400 text-slate-600">
                Results status: {benchmarks.status}
              </span>
            )}
          </div>
          <p className="sans text-xs text-slate-500 mt-5 max-w-2xl mx-auto">
            The model outputs affine-invariant <em>relative inverse depth</em> — not metric metres.
            Fidelity numbers are drift vs the FP32 teacher, not LiDAR ground-truth accuracy.
          </p>
        </div>
      </header>

      <Section id="explorer" n="01 · Qualitative" title="Interactive Qualitative Explorer">
        <p className={sub}>Drag the split to compare RGB against depth. Switch FP32 / INT8 / error
          heatmap, change colormap, and toggle the relative near-field hazard ROI.</p>
        <Explorer scenes={scenes} />
      </Section>

      <Section id="benchmarks" n="02 · Quantitative" title="Benchmark Dashboard">
        <p className={sub}>Every number below is read from <span className="mono">data/benchmarks.json</span>
          {benchmarks.generated_at ? <> (generated <span className="mono">{benchmarks.generated_at}</span>)</> : null}.
          The Snapdragon 695 column stays explicitly pending until the on-device Flutter run.</p>
        <Dashboard variants={variants} />
      </Section>

      <Section id="temporal" n="03 · Video" title="Temporal Video Consistency Lab">
        <p className={sub}>Per-frame depth flickers; exponential smoothing trades flicker against lag.
          The ablation chart plots that trade-off for each α.</p>
        <Temporal frames={frames} rows={alphas} />
      </Section>

      <Section id="live" n="04 · Try It" title="Live In-Browser Inference">
        <p className={sub}>Optional and explicit: no model weights download until you ask.</p>
        <LiveInference />
      </Section>

      <Section id="methodology" n="05 · Method" title="Methodology, Equations & Reproducibility">
        <div className="grid md:grid-cols-2 gap-5 text-[15px] leading-relaxed">
          <div className="border border-slate-300 bg-white p-5">
            <h3 className="sans font-semibold mb-3">Temporal smoothing</h3>
            <p className="eq">D̂<sub>t</sub> = α·D<sub>t</sub> + (1 − α)·D̂<sub>t−1</sub></p>
            <p className="text-sm text-slate-600 mt-1">Exponential moving average (EMA) over normalized
              inverse-depth maps D<sub>t</sub>.</p>
            <p className="eq mt-4">α<sub>t</sub>(x) = clip(α<sub>min</sub> + k·|D<sub>t</sub>(x) − D̂<sub>t−1</sub>(x)|, α<sub>min</sub>, 1)</p>
            <p className="text-sm text-slate-600 mt-1">Adaptive EMA: trust the new frame more where depth
              changed a lot (motion / occlusion), smooth harder where it is stable.</p>
            <h3 className="sans font-semibold mt-5 mb-2">Hazard overlay</h3>
            <p className="text-sm text-slate-600">Pixels above a high percentile of normalized inverse depth
              are flagged as a <em>relative near-field</em> region. It is a heuristic on relative depth —
              it does not estimate distance in metres and is not a safety system.</p>
          </div>
          <div className="border border-slate-300 bg-white p-5">
            <h3 className="sans font-semibold mb-3">Fidelity vs FP32 teacher</h3>
            <ul className="space-y-2 text-sm">
              <li><span className="eq">MAE = mean |D<sub>var</sub> − D<sub>fp32</sub>|</span></li>
              <li><span className="eq">RMSE = √( mean (D<sub>var</sub> − D<sub>fp32</sub>)² )</span></li>
              <li><span className="eq">AbsRel = mean |D<sub>var</sub> − D<sub>fp32</sub>| / (|D<sub>fp32</sub>| + ε)</span></li>
              <li><strong>SSIM</strong> — structural similarity of the two depth maps (luminance, contrast, structure).</li>
              <li><span className="eq">Sobel corr. = Pearson( |∇D<sub>var</sub>| , |∇D<sub>fp32</sub>| )</span>
                <span className="text-slate-600"> — do depth edges survive compression?</span></li>
              <li><strong>Pearson / Spearman</strong> — linear / rank correlation of depth values.</li>
              <li><strong>Flicker L1</strong> = <span className="eq">mean<sub>t</sub> |D̂<sub>t</sub> − D̂<sub>t−1</sub>|</span>;
                <strong> MAE vs raw</strong> measures lag introduced by smoothing.</li>
            </ul>
          </div>
          <div className="border border-slate-300 bg-white p-5">
            <h3 className="sans font-semibold mb-3">Reproduce</h3>
            <pre className="mono text-xs bg-slate-900 text-slate-100 p-3 overflow-x-auto">{`git clone https://github.com/i-am-gk/EdgeDepth
cd EdgeDepth
# 1) run the ML benchmark (writes results/*.json + assets)
#    see ml_pipeline/README in the repo for the single command
# 2) sync results into this site and build
cd web && npm install && npm run sync-results && npm run build`}</pre>
            <h3 className="sans font-semibold mt-5 mb-2">Environment</h3>
            <ul className="mono text-xs space-y-1 text-slate-700">
              <li>cpu: {hw.cpu ?? "pending"}</li>
              <li>os: {hw.os ?? "pending"} · python: {hw.python ?? "pending"}</li>
              {Object.entries(hw.packages ?? {}).map(([k, v]) => <li key={k}>{k}: {v}</li>)}
              {Object.keys(hw.packages ?? {}).length === 0 && <li>packages: pending hardware_info.json</li>}
            </ul>
          </div>
          <div className="border border-slate-300 bg-white p-5">
            <h3 className="sans font-semibold mb-3">Attribution &amp; limitations</h3>
            <ul className="text-sm space-y-2 list-disc pl-5 text-slate-700">
              <li>Base model: <strong>Depth Anything V2</strong> (Yang et al., 2024), Small variant,
                Apache-2.0. This project benchmarks compression of that model; it does not retrain it.</li>
              <li>Output is affine-invariant relative inverse depth: ordering and structure are
                meaningful, absolute scale/shift are not. No metric-distance claims are made.</li>
              <li>Fidelity is drift against the FP32 teacher on identical inputs, not accuracy
                against LiDAR or other ground truth.</li>
              <li>Latency is measured on the sandbox CPU named above. Phone numbers
                (Snapdragon 695) are pending the on-device run and are shown as pending, never extrapolated.</li>
              <li>Scene imagery and licences are recorded in the repository manifest alongside the assets.</li>
            </ul>
          </div>
        </div>
      </Section>

      <footer className="border-t border-slate-300 bg-white">
        <div className="max-w-5xl mx-auto px-5 py-8 sans text-xs text-slate-500 flex flex-wrap gap-3 justify-between">
          <span>EdgeDepth · Ghani Abdul Rehman Khan</span>
          <span>Depth Anything V2 (Yang et al., 2024) · Apache-2.0 · Relative inverse depth only</span>
          <a className="underline" href="https://github.com/i-am-gk/EdgeDepth" target="_blank" rel="noreferrer">github.com/i-am-gk/EdgeDepth</a>
        </div>
      </footer>
    </main>
  );
}
