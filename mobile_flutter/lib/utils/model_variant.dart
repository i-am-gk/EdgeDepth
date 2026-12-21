/// The three ONNX precision variants benchmarked by EdgeDepth.
///
/// All three are exports of the same Depth-Anything-V2-Small weights
/// (Apache 2.0): FP32 baseline, FP16, and INT8 dynamic quantization.
/// LiteRT/TFLite conversion was attempted separately; its outcome is
/// documented in the repo root, not assumed here.
enum ModelVariant {
  fp32(
    label: 'FP32',
    assetPath: 'assets/models/depth_anything_v2_small_fp32.onnx',
    fileName: 'depth_anything_v2_small_fp32.onnx',
    description: 'Full-precision baseline export.',
  ),
  fp16(
    label: 'FP16',
    assetPath: 'assets/models/depth_anything_v2_small_fp16.onnx',
    fileName: 'depth_anything_v2_small_fp16.onnx',
    description: 'Half-precision export; smaller, may run faster on GPU/NPU '
        'execution providers, CPU benefit varies.',
  ),
  int8(
    label: 'INT8',
    assetPath: 'assets/models/depth_anything_v2_small_int8.onnx',
    fileName: 'depth_anything_v2_small_int8.onnx',
    description: 'INT8 dynamic quantization (weights quantized, activations '
        'quantized at runtime); usually keeps FP32 model inputs/outputs.',
  );

  const ModelVariant({
    required this.label,
    required this.assetPath,
    required this.fileName,
    required this.description,
  });

  /// Short label used in the UI and in benchmark JSON (`model.variant`).
  final String label;

  /// Flutter asset key the ONNX file must be placed at.
  final String assetPath;

  /// Bare file name, recorded in benchmark JSON (`model.file`).
  final String fileName;

  final String description;
}
