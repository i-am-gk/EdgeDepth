import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';

import '../utils/model_variant.dart';

/// Fixed model input resolution for EdgeDepth (width = height = 392).
/// 392 is a multiple of the ViT patch size 14 (392 / 14 = 28), which is
/// why Depth-Anything-V2 uses it as a standard inference size.
const int depthInputSize = 392;

/// ImageNet normalization constants used by Depth-Anything-V2.
const List<double> imageNetMean = <double>[0.485, 0.456, 0.406];
const List<double> imageNetStd = <double>[0.229, 0.224, 0.225];

/// Thrown for user-actionable engine problems (missing model asset,
/// unexpected tensor shape, ...). The message is shown in the UI as-is.
class DepthEngineException implements Exception {
  const DepthEngineException(this.message);

  final String message;

  @override
  String toString() => message;
}

/// Raw model output plus the time spent inside the ONNX Runtime session.
class RawDepthOutput {
  const RawDepthOutput({
    required this.values,
    required this.width,
    required this.height,
    required this.inferenceMs,
  });

  /// Row-major relative inverse depth, unnormalized.
  /// Larger value = nearer (Depth-Anything-V2 convention).
  final Float32List values;
  final int width;
  final int height;

  /// Milliseconds spent in `OrtSession.run` only. Tensor creation,
  /// preprocessing and postprocessing are excluded, so benchmark numbers
  /// are comparable with the desktop pipeline's inference-only timing.
  final double inferenceMs;
}

/// Normalized depth ready for display and hazard analysis.
class DepthResult {
  const DepthResult({
    required this.normalizedInverseDepth,
    required this.width,
    required this.height,
    required this.inferenceMs,
    required this.variant,
  });

  /// Row-major, [width] x [height], values in [0, 1].
  /// 1.0 = nearest in this frame, 0.0 = farthest. RELATIVE ONLY:
  /// affine-invariant inverse depth has no metric scale, so these
  /// numbers must never be presented as meters.
  final Float32List normalizedInverseDepth;
  final int width;
  final int height;
  final double inferenceMs;
  final ModelVariant variant;
}

/// Abstraction over the inference backend.
///
/// The app only talks to this interface, so the ONNX Runtime plugin can
/// be swapped (or a LiteRT backend added, if that conversion succeeds)
/// by writing one new implementation instead of touching the UI.
abstract class DepthEngine {
  ModelVariant? get loadedVariant;
  int get threads;
  bool get isLoaded;

  /// Loads [variant]'s model asset. No-op if that exact variant/thread
  /// combination is already loaded.
  Future<void> load(ModelVariant variant, {int threads = 4});

  /// Runs inference on a preprocessed CHW tensor
  /// (shape [1, 3, depthInputSize, depthInputSize], ImageNet-normalized).
  Future<RawDepthOutput> runInference(Float32List chwInput);

  /// Convenience: inference + normalization for display.
  Future<DepthResult> run(Float32List chwInput);

  Future<void> dispose();
}

/// [DepthEngine] backed by ONNX Runtime via the `flutter_onnxruntime`
/// plugin (the maintained pub.dev plugin; there is no package literally
/// named `onnxruntime_flutter`).
class OnnxDepthEngine implements DepthEngine {
  OnnxDepthEngine();

  final OnnxRuntime _ort = OnnxRuntime();
  OrtSession? _session;
  ModelVariant? _loadedVariant;
  int _threads = 4;
  String? _inputName;
  String? _outputName;

  @override
  ModelVariant? get loadedVariant => _loadedVariant;

  @override
  int get threads => _threads;

  @override
  bool get isLoaded => _session != null;

  /// Input tensor name reported by the loaded model (for debugging the
  /// export). Null until a model is loaded.
  String? get inputName => _inputName;

  /// Output tensor name reported by the loaded model.
  String? get outputName => _outputName;

  @override
  Future<void> load(ModelVariant variant, {int threads = 4}) async {
    if (_session != null && _loadedVariant == variant && _threads == threads) {
      return;
    }
    await _closeSession();
    final OrtSessionOptions options = OrtSessionOptions(
      intraOpNumThreads: threads,
      interOpNumThreads: 1,
      // CPU only, deliberately: benchmark numbers must state the provider
      // that actually ran. TODO(edge): try NNAPI / XNNPACK providers as a
      // separate, clearly-labelled benchmark column if desired; do not
      // silently mix providers into the CPU numbers.
      providers: <OrtProvider>[OrtProvider.CPU],
    );
    try {
      _session = await _ort.createSessionFromAsset(
        variant.assetPath,
        options: options,
      );
    } catch (e) {
      throw DepthEngineException(
        'Could not load ${variant.fileName} from ${variant.assetPath}.\n'
        'Place the exported ONNX file in mobile_flutter/assets/models/ '
        'and re-run the app so it is bundled as an asset.\n'
        'Original error: $e',
      );
    }
    _loadedVariant = variant;
    _threads = threads;
    // Use whatever names the export actually has instead of hard-coding
    // e.g. "pixel_values"/"predicted_depth", which differ between export
    // scripts. TODO(edge): if the export ever gains extra inputs
    // (e.g. a mask), select them explicitly here instead of taking first.
    final List<String> inputs = _session!.inputNames;
    final List<String> outputs = _session!.outputNames;
    if (inputs.isEmpty || outputs.isEmpty) {
      await _closeSession();
      throw const DepthEngineException(
        'Loaded model reports no inputs/outputs; the ONNX export looks '
        'invalid. Re-run the ml_pipeline export and try again.',
      );
    }
    _inputName = inputs.first;
    _outputName = outputs.first;
  }

  @override
  Future<RawDepthOutput> runInference(Float32List chwInput) async {
    final OrtSession? session = _session;
    final String? inputName = _inputName;
    final String? outputName = _outputName;
    if (session == null || inputName == null || outputName == null) {
      throw const DepthEngineException(
        'No model loaded. Load a model variant before running inference.',
      );
    }
    final int expected = 3 * depthInputSize * depthInputSize;
    if (chwInput.length != expected) {
      throw DepthEngineException(
        'Input tensor has ${chwInput.length} values, expected $expected '
        '(1x3x${depthInputSize}x$depthInputSize).',
      );
    }

    OrtValue input = await OrtValue.fromList(
      chwInput,
      <int>[1, 3, depthInputSize, depthInputSize],
    );
    // TODO(edge): an FP16 export may declare a float16 input tensor, in
    // which case the float32 tensor above will be rejected by ONNX
    // Runtime. If that happens with the real export, flip this flag for
    // the FP16 variant. INT8 dynamic quantization normally keeps FP32
    // inputs/outputs, so it should not need conversion.
    const bool fp16ModelExpectsFloat16Input = false;
    if (fp16ModelExpectsFloat16Input &&
        _loadedVariant == ModelVariant.fp16) {
      final OrtValue converted = await input.to(OrtDataType.float16);
      await input.dispose();
      input = converted;
    }

    final Map<String, OrtValue> outputs;
    final Stopwatch stopwatch = Stopwatch()..start();
    try {
      outputs = await session.run(<String, OrtValue>{inputName: input});
    } catch (e) {
      await input.dispose();
      throw DepthEngineException('ONNX Runtime inference failed: $e');
    }
    stopwatch.stop();
    await input.dispose();

    try {
      final OrtValue? output = outputs[outputName] ??
          (outputs.isEmpty ? null : outputs.values.first);
      if (output == null) {
        throw const DepthEngineException(
          'Model produced no output tensor.',
        );
      }
      final List<dynamic> flat = await output.asFlattenedList();
      // Defensive conversion in case the plugin exposes shape as a
      // loosely-typed list in some version.
      final List<int> shape =
          output.shape.map((dynamic e) => (e as num).toInt()).toList();
      final (int width, int height) = _inferWidthHeight(shape, flat.length);
      final Float32List values = Float32List(flat.length);
      for (int i = 0; i < flat.length; i++) {
        final Object? v = flat[i];
        values[i] = v is num ? v.toDouble() : 0.0;
      }
      return RawDepthOutput(
        values: values,
        width: width,
        height: height,
        inferenceMs: stopwatch.elapsedMicroseconds / 1000.0,
      );
    } finally {
      for (final OrtValue tensor in outputs.values) {
        await tensor.dispose();
      }
    }
  }

  @override
  Future<DepthResult> run(Float32List chwInput) async {
    final RawDepthOutput raw = await runInference(chwInput);
    return DepthResult(
      normalizedInverseDepth: normalizeInverseDepth(raw.values),
      width: raw.width,
      height: raw.height,
      inferenceMs: raw.inferenceMs,
      variant: _loadedVariant ?? ModelVariant.fp32,
    );
  }

  @override
  Future<void> dispose() => _closeSession();

  Future<void> _closeSession() async {
    final OrtSession? session = _session;
    _session = null;
    _loadedVariant = null;
    _inputName = null;
    _outputName = null;
    if (session != null) {
      await session.close();
    }
  }

  /// Output shape is typically [1, H, W] or [1, 1, H, W] depending on
  /// the export. Take the last two dims; fall back to a square root of
  /// the element count if the shape looks unusable.
  (int, int) _inferWidthHeight(List<int> shape, int elementCount) {
    if (shape.length >= 2) {
      final int height = shape[shape.length - 2];
      final int width = shape[shape.length - 1];
      if (width > 0 && height > 0 && width * height == elementCount) {
        return (width, height);
      }
    }
    final int side = math.sqrt(elementCount).round();
    if (side * side == elementCount) {
      return (side, side);
    }
    throw DepthEngineException(
      'Unexpected output shape $shape with $elementCount values; '
      'cannot reshape it into a depth map.',
    );
  }
}

/// Normalizes raw inverse depth to [0, 1] for display.
///
/// Clips to the 2nd–98th percentile range first so a few extreme pixels
/// do not wash out the whole map, then min-max scales. This is a
/// visualization step only; it does not create metric depth.
Float32List normalizeInverseDepth(Float32List raw) {
  if (raw.isEmpty) {
    return Float32List(0);
  }
  final List<double> sorted = raw.map((double v) => v).toList()..sort();
  final double lo = _percentileOfSorted(sorted, 0.02);
  final double hi = _percentileOfSorted(sorted, 0.98);
  final double range = hi - lo;
  final Float32List out = Float32List(raw.length);
  if (range <= 0 || !range.isFinite) {
    return out; // Flat map: everything at the far end.
  }
  for (int i = 0; i < raw.length; i++) {
    final double v = raw[i];
    out[i] = v.isFinite ? ((v - lo) / range).clamp(0.0, 1.0) : 0.0;
  }
  return out;
}

double _percentileOfSorted(List<double> sorted, double q) {
  if (sorted.length == 1) {
    return sorted.first;
  }
  final double rank = q * (sorted.length - 1);
  final int lo = rank.floor();
  final int hi = rank.ceil();
  if (lo == hi) {
    return sorted[lo];
  }
  final double f = rank - lo;
  return sorted[lo] * (1.0 - f) + sorted[hi] * f;
}

/// Image -> model-input preprocessing, shared by the home screen and
/// (via [syntheticInput]) the benchmark.
class DepthPreprocessor {
  const DepthPreprocessor._();

  /// Decodes [imageBytes] (JPEG/PNG/...), resizes to
  /// [depthInputSize]x[depthInputSize], and returns a CHW float tensor
  /// normalized with ImageNet mean/std.
  ///
  /// Note: the resize stretches the image to a square (no letterboxing),
  /// matching a fixed-input benchmark. Aspect-ratio distortion is a
  /// known simplification; TODO(edge): add letterbox mode if qualitative
  /// results on portrait photos look stretched.
  static Future<Float32List> fromImageBytes(Uint8List imageBytes) async {
    final ui.Codec codec = await ui.instantiateImageCodec(
      imageBytes,
      targetWidth: depthInputSize,
      targetHeight: depthInputSize,
    );
    final ui.FrameInfo frame = await codec.getNextFrame();
    final ui.Image image = frame.image;
    try {
      final ByteData? byteData =
          await image.toByteData(format: ui.ImageByteFormat.rawRgba);
      if (byteData == null) {
        throw const DepthEngineException(
          'Could not decode the selected image into pixels.',
        );
      }
      return fromRgbaBytes(byteData.buffer.asUint8List());
    } finally {
      image.dispose();
    }
  }

  /// Converts packed RGBA bytes ([depthInputSize] square) to a
  /// normalized CHW tensor. Alpha is ignored.
  static Float32List fromRgbaBytes(Uint8List rgba) {
    const int size = depthInputSize;
    const int plane = size * size;
    if (rgba.length < plane * 4) {
      throw DepthEngineException(
        'RGBA buffer too small: ${rgba.length} bytes for ${size}x$size.',
      );
    }
    final Float32List chw = Float32List(3 * plane);
    for (int i = 0; i < plane; i++) {
      final int src = i * 4;
      for (int c = 0; c < 3; c++) {
        final double pixel = rgba[src + c] / 255.0;
        chw[c * plane + i] = (pixel - imageNetMean[c]) / imageNetStd[c];
      }
    }
    return chw;
  }

  /// Deterministic synthetic input for benchmarking: a smooth gradient
  /// "scene" run through the same normalization. Using a fixed input
  /// keeps benchmark runs comparable and independent of photo choice.
  /// Latency does not depend on image content for this model, but a
  /// fixed input removes one more variable.
  static Float32List syntheticInput() {
    const int size = depthInputSize;
    const int plane = size * size;
    final Float32List chw = Float32List(3 * plane);
    for (int y = 0; y < size; y++) {
      for (int x = 0; x < size; x++) {
        final int i = y * size + x;
        final double r = x / (size - 1);
        final double g = y / (size - 1);
        final double b = 0.5 + 0.5 * math.sin((x + y) / size * math.pi);
        chw[i] = (r - imageNetMean[0]) / imageNetStd[0];
        chw[plane + i] = (g - imageNetMean[1]) / imageNetStd[1];
        chw[2 * plane + i] = (b - imageNetMean[2]) / imageNetStd[2];
      }
    }
    return chw;
  }
}
