export type Num = number | null | undefined;
export interface Variant { id:string; label:string; format?:string; precision?:string;
  size_mb?:Num; compression_ratio?:Num;
  latency_ms?:{mean?:Num;std?:Num;p50?:Num;p95?:Num}; fps?:Num;
  fidelity?:{mae?:Num;rmse?:Num;absrel?:Num;pearson?:Num;spearman?:Num;ssim?:Num;sobel_corr?:Num}; }
export interface Scene { id:string; title?:string; description?:string; rgb?:string;
  depth_fp32?:string; depth_int8?:string; error?:string;
  hazard_roi?:{x:number;y:number;w:number;h:number;label?:string}|null; }
export interface TemporalFrame { index:number; rgb?:string; raw?:string; ema?:string; adaptive?:string; composite?:string; }
export const fmt=(v:Num,d=2)=> v===null||v===undefined||Number.isNaN(v) ? "—" : Number(v).toFixed(d);
