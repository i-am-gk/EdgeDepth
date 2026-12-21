"""Export Depth-Anything-V2-Small to ONNX variants; attempt LiteRT.

Variants (models/, gitignored; this script reproduces them):
  depth_392_fp32.onnx   ONNX FP32, opset 18, dynamic batch, fixed 392x392
  depth_392_fp16.onnx   FP16 via onnxconverter-common (CPU EP may upcast)
  depth_392_int8_dyn.onnx  INT8 dynamic quantization (MatMul/Gemm weights)
  depth_392_int8_static.onnx  static QDQ calibration attempt (kept only if
                              inference + sanity pass; else error logged)
  depth_518_fp32.onnx   secondary resolution FP32 (if time)
Wrapper returns only predicted_depth (relative inverse depth).
Outcomes/errors are written to docs/export_notes.md (appended section
is regenerated) and results/export_manifest.json.
"""
from __future__ import annotations
import json, sys, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import (MODEL_ID, MODELS, RESULTS, ROOT, PRIMARY, SECONDARY,
                    load_rgb, preprocess, frame_paths, sha256, write_json,
                    normalise01)
import numpy as np

NOTES = []

def note(s: str):
    print(s); NOTES.append(s)

def load_torch_model():
    import torch
    from transformers import AutoModelForDepthEstimation
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID)
    model.eval()
    return torch, model

class Wrapper:
    pass

def make_wrapper(torch, model):
    class W(torch.nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m
        def forward(self, pixel_values):
            return self.m(pixel_values=pixel_values).predicted_depth
    return W(model).eval()

def export_onnx(torch, wrapper, size: int, dest: Path):
    dummy = torch.randn(1, 3, size, size)
    with torch.no_grad():
        ref = wrapper(dummy)
    note(f"- PyTorch forward {size}x{size}: output shape {tuple(ref.shape)}, "
         f"range [{float(ref.min()):.4f}, {float(ref.max()):.4f}] (random input)")
    torch.onnx.export(
        wrapper, dummy, str(dest), input_names=["pixel_values"],
        output_names=["predicted_depth"], opset_version=18,
        dynamic_axes={"pixel_values": {0: "batch"},
                      "predicted_depth": {0: "batch"}},
        do_constant_folding=True, dynamo=False)
    import onnx
    onnx.checker.check_model(onnx.load(str(dest)))
    note(f"- Exported {dest.name} ({dest.stat().st_size/1e6:.2f} MB), "
         f"opset 18, dynamic batch, fixed {size}x{size}, onnx.checker OK")

def ort_session(path: Path, threads: int = 4):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

def sanity(path: Path, size: int = PRIMARY) -> dict:
    paths = frame_paths()
    if not paths:
        return {"ok": False, "error": "no frames in data/frames"}
    x = preprocess(load_rgb(paths[0], size))
    sess = ort_session(path)
    if "float16" in sess.get_inputs()[0].type:
        x = x.astype(np.float16)
    y = sess.run(None, {"pixel_values": x})[0].astype(np.float32)
    ok = bool(np.isfinite(y).all() and y.std() > 1e-6)
    return {"ok": ok, "shape": list(y.shape), "min": float(y.min()),
            "max": float(y.max()), "mean": float(y.mean()),
            "std": float(y.std())}

def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    manifest = {"model_id": MODEL_ID, "artifacts": {}, "attempts": {}}
    torch, model = load_torch_model()
    n_params = sum(p.numel() for p in model.parameters())
    note(f"# Export notes\n\nModel: `{MODEL_ID}` via transformers "
         f"`AutoModelForDepthEstimation`. Parameters: {n_params:,} "
         f"(counted from loaded model). Output `predicted_depth` is "
         f"affine-invariant relative inverse depth, not metres.\n")
    wrapper = make_wrapper(torch, model)

    # --- FP32 primary ---
    fp32 = MODELS / f"depth_{PRIMARY}_fp32.onnx"
    export_onnx(torch, wrapper, PRIMARY, fp32)
    manifest["attempts"]["onnx_fp32_392"] = sanity(fp32)
    note(f"- ONNX FP32 sanity: {manifest['attempts']['onnx_fp32_392']}")

    # --- FP16 ---
    try:
        import onnx
        # onnxconverter-common 1.16.0 + onnx 1.24: keep_io_types=True
        # crashes in remove_unnecessary_cast_node; keep_io_types=False
        # produces a model ORT rejects (Cast type mismatch). The ORT
        # transformers converter works if Resize+Pow stay FP32 (FP16
        # Resize cubic scales are rejected by CPU EP; Pow has no CPU
        # FP16 kernel). I/O stays FP32.
        from onnxruntime.transformers.float16 import convert_float_to_float16
        m = onnx.load(str(fp32))
        m16 = convert_float_to_float16(m, keep_io_types=True,
                                       op_block_list=["Resize", "Pow"])
        fp16 = MODELS / f"depth_{PRIMARY}_fp16.onnx"
        onnx.save(m16, str(fp16))
        s = sanity(fp16)
        manifest["attempts"]["onnx_fp16_392"] = s
        note(f"- FP16 (ORT transformers converter, Resize+Pow blocked to FP32, I/O FP32; onnxconverter-common failed both keep_io_types modes in this version combo): "
             f"{fp16.stat().st_size/1e6:.2f} MB, sanity {s}. "
             f"Note: ONNX Runtime CPU EP may upcast FP16 ops internally; "
             f"latency is measured as-is, no speedup is assumed.")
        if not s["ok"]:
            fp16.unlink(); note("- FP16 removed: sanity failed.")
    except Exception:
        (MODELS / f"depth_{PRIMARY}_fp16.onnx").unlink(missing_ok=True)
        manifest["attempts"]["onnx_fp16_392"] = {"ok": False,
                                                 "error": traceback.format_exc()}
        note(f"- FP16 FAILED:\n```\n{traceback.format_exc()}```")

    # --- INT8 dynamic ---
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        int8 = MODELS / f"depth_{PRIMARY}_int8_dyn.onnx"
        quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
        s = sanity(int8)
        manifest["attempts"]["onnx_int8_dynamic_392"] = s
        note(f"- INT8 dynamic (weight_type=QInt8): "
             f"{int8.stat().st_size/1e6:.2f} MB, sanity {s}")
        if not s["ok"]:
            int8.unlink(); note("- INT8 dynamic removed: sanity failed.")
    except Exception:
        manifest["attempts"]["onnx_int8_dynamic_392"] = {
            "ok": False, "error": traceback.format_exc()}
        note(f"- INT8 dynamic FAILED:\n```\n{traceback.format_exc()}```")

    # --- INT8 static QDQ calibration attempt ---
    try:
        from onnxruntime.quantization import (quantize_static, QuantType,
                                              QuantFormat, CalibrationDataReader)
        class Reader(CalibrationDataReader):
            def __init__(self):
                self.data = iter(
                    {"pixel_values": preprocess(load_rgb(p, PRIMARY))}
                    for p in frame_paths()[:8])
            def get_next(self):
                return next(self.data, None)
        static = MODELS / f"depth_{PRIMARY}_int8_static.onnx"
        quantize_static(str(fp32), str(static), Reader(),
                        quant_format=QuantFormat.QDQ,
                        weight_type=QuantType.QInt8,
                        activation_type=QuantType.QUInt8)
        s = sanity(static)
        # extra sanity: correlation vs FP32 on first frame
        x = preprocess(load_rgb(frame_paths()[0], PRIMARY))
        y_ref = normalise01(ort_session(fp32).run(None, {"pixel_values": x})[0][0])
        y_q = normalise01(ort_session(static).run(None, {"pixel_values": x})[0][0])
        corr = float(np.corrcoef(y_ref.ravel(), y_q.ravel())[0, 1])
        s["pearson_vs_fp32_frame0"] = corr
        manifest["attempts"]["onnx_int8_static_qdq_392"] = s
        note(f"- INT8 static QDQ (calibrated on 8 frames): "
             f"{static.stat().st_size/1e6:.2f} MB, sanity {s}")
        if not s["ok"] or corr < 0.9:
            static.unlink()
            note("- INT8 static removed: sanity/correlation gate failed "
                 "(kept only if inference + sanity pass).")
    except Exception:
        manifest["attempts"]["onnx_int8_static_qdq_392"] = {
            "ok": False, "error": traceback.format_exc()}
        note(f"- INT8 static QDQ FAILED (exact error):\n```\n"
             f"{traceback.format_exc()}```")

    # --- secondary 518 FP32 ---
    try:
        fp32_518 = MODELS / f"depth_{SECONDARY}_fp32.onnx"
        export_onnx(torch, wrapper, SECONDARY, fp32_518)
        manifest["attempts"]["onnx_fp32_518"] = sanity(fp32_518, SECONDARY)
        note(f"- ONNX FP32 518 sanity: {manifest['attempts']['onnx_fp32_518']}")
    except Exception:
        manifest["attempts"]["onnx_fp32_518"] = {"ok": False,
                                                 "error": traceback.format_exc()}
        note(f"- 518 export FAILED:\n```\n{traceback.format_exc()}```")

    # --- LiteRT attempt ---
    # Install note (2026-12-21): `pip install litert-torch` (0.11.1) would
    # downgrade torch 2.16.0+cpu -> 2.14.1 and pull a CUDA/JAX stack
    # (pip --dry-run). Instead installed --no-deps: litert-torch,
    # ai-edge-litert, litert-converter, jax, jaxlib, opt_einsum, absl-py,
    # immutabledict, xdsl, torchao, litert-quantizer, sentencepiece;
    # import then succeeded and conversion below is the real outcome.
    note("- LiteRT install: full `pip install litert-torch` would "
         "downgrade torch and pull CUDA/JAX (dry-run); used --no-deps "
         "installs of litert-torch/ai-edge-litert/litert-converter/jax/"
         "jaxlib/torchao/litert-quantizer + small deps, import OK.")
    try:
        import litert_torch  # noqa: F401
        note(f"- litert_torch import OK, version "
             f"{getattr(litert_torch, '__version__', 'unknown')}; "
             f"conversion attempted in separate step if present.")
        manifest["attempts"]["litert"] = {"import_ok": True}
        try:
            sample = (torch.randn(1, 3, PRIMARY, PRIMARY),)
            edge = litert_torch.convert(wrapper, sample)
            dest = MODELS / f"depth_{PRIMARY}.tflite"
            edge.export(str(dest))
            note(f"- LiteRT conversion SUCCEEDED: {dest.name} "
                 f"{dest.stat().st_size/1e6:.2f} MB")
            # verify it actually runs and matches FP32 ONNX on frame 0
            from ai_edge_litert.interpreter import Interpreter
            interp = Interpreter(model_path=str(dest), num_threads=4)
            interp.allocate_tensors()
            inp = interp.get_input_details()[0]
            outd = interp.get_output_details()[0]
            x = preprocess(load_rgb(frame_paths()[0], PRIMARY))
            interp.set_tensor(inp["index"], x); interp.invoke()
            y = interp.get_tensor(outd["index"])
            y_ref = ort_session(fp32).run(None, {"pixel_values": x})[0]
            corr = float(np.corrcoef(normalise01(y.ravel()),
                                     normalise01(y_ref.ravel()))[0, 1])
            note(f"- LiteRT verified: input {list(inp['shape'])} "
                 f"{inp['dtype'].__name__}, output {list(outd['shape'])}, "
                 f"Pearson vs ONNX FP32 frame0 = {corr:.6f}")
            manifest["attempts"]["litert"]["verify_pearson_vs_fp32"] = corr
            manifest["attempts"]["litert"].update(
                {"converted": True, "file": dest.name})
        except Exception:
            manifest["attempts"]["litert"].update(
                {"converted": False, "error": traceback.format_exc()})
            note(f"- LiteRT conversion FAILED (exact error):\n```\n"
                 f"{traceback.format_exc()}```\nNo .tflite is claimed.")
    except Exception:
        manifest["attempts"]["litert"] = {"import_ok": False,
                                          "error": traceback.format_exc()}
        note(f"- LiteRT unavailable in this environment (exact error):\n"
             f"```\n{traceback.format_exc()}```\n"
             f"No .tflite artifact exists; ONNX is the exported format. "
             f"Snapdragon 695: Pending on-device run.")

    for p in sorted(MODELS.glob("*")):
        if p.is_file():
            manifest["artifacts"][p.name] = {
                "bytes": p.stat().st_size,
                "mb": round(p.stat().st_size / 1e6, 3),
                "sha256": sha256(p)}
    write_json(RESULTS / "export_manifest.json", manifest)
    (ROOT / "docs" / "export_notes.md").write_text("\n".join(NOTES) + "\n")
    print(json.dumps(manifest["artifacts"], indent=2))

if __name__ == "__main__":
    main()
