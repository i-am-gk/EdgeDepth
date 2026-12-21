# Export notes

Model: `depth-anything/Depth-Anything-V2-Small-hf` via transformers `AutoModelForDepthEstimation`. Parameters: 24,785,089 (counted from loaded model). Output `predicted_depth` is affine-invariant relative inverse depth, not metres.

- PyTorch forward 392x392: output shape (1, 392, 392), range [2.2062, 3.4844] (random input)
- Exported depth_392_fp32.onnx (99.13 MB), opset 18, dynamic batch, fixed 392x392, onnx.checker OK
- ONNX FP32 sanity: {'ok': True, 'shape': [1, 392, 392], 'min': 0.16953766345977783, 'max': 7.508744239807129, 'mean': 2.0525617599487305, 'std': 2.0012991428375244}
- FP16 (ORT transformers converter, Resize+Pow blocked to FP32, I/O FP32; onnxconverter-common failed both keep_io_types modes in this version combo): 49.82 MB, sanity {'ok': True, 'shape': [1, 392, 392], 'min': 0.1702880859375, 'max': 7.51171875, 'mean': 2.0534253120422363, 'std': 2.0021169185638428}. Note: ONNX Runtime CPU EP may upcast FP16 ops internally; latency is measured as-is, no speedup is assumed.
- INT8 dynamic (weight_type=QInt8): 27.28 MB, sanity {'ok': True, 'shape': [1, 392, 392], 'min': 0.1200525313615799, 'max': 7.449674606323242, 'mean': 2.0045223236083984, 'std': 1.97190523147583}
- INT8 static QDQ (calibrated on 8 frames): 27.35 MB, sanity {'ok': True, 'shape': [1, 392, 392], 'min': 0.029446054250001907, 'max': 6.272009372711182, 'mean': 1.6409759521484375, 'std': 1.6582187414169312, 'pearson_vs_fp32_frame0': 0.9907445727059885}
- PyTorch forward 518x518: output shape (1, 518, 518), range [2.1849, 4.2244] (random input)
- Exported depth_518_fp32.onnx (99.13 MB), opset 18, dynamic batch, fixed 518x518, onnx.checker OK
- ONNX FP32 518 sanity: {'ok': True, 'shape': [1, 518, 518], 'min': 0.08869397640228271, 'max': 9.46296501159668, 'mean': 2.6531553268432617, 'std': 2.696044445037842}
- LiteRT install: full `pip install litert-torch` would downgrade torch and pull CUDA/JAX (dry-run); used --no-deps installs of litert-torch/ai-edge-litert/litert-converter/jax/jaxlib/torchao/litert-quantizer + small deps, import OK.
- litert_torch import OK, version 0.11.1; conversion attempted in separate step if present.
- LiteRT conversion SUCCEEDED: depth_392.tflite 99.50 MB
- LiteRT verified: input [np.int32(1), np.int32(3), np.int32(392), np.int32(392)] float32, output [np.int32(1), np.int32(392), np.int32(392)], Pearson vs ONNX FP32 frame0 = 1.000000
