import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import '../services/depth_engine.dart';
import '../utils/colormaps.dart';
import '../utils/ema.dart';
import '../utils/hazard.dart';
import '../utils/model_variant.dart';
import '../widgets/depth_view.dart';
import 'benchmark_screen.dart';

/// Where the current image came from. Camera here means a single capture
/// through the system camera (via image_picker).
///
/// TODO(edge): live camera preview with continuous depth would need the
/// `camera` plugin + frame throttling + isolate offloading so inference
/// never blocks the UI thread. The EMA smoother and hazard overlay are
/// already frame-oriented, so that upgrade mainly adds a frame source;
/// it is deliberately not half-built in this scaffold.
enum ImageSourceKind {
  gallery('Gallery'),
  camera('Camera'),
  sample('Sample');

  const ImageSourceKind(this.label);

  final String label;
}

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  final OnnxDepthEngine _engine = OnnxDepthEngine();
  final ImagePicker _picker = ImagePicker();
  final EmaSmoother _ema = EmaSmoother();

  ModelVariant _variant = ModelVariant.fp32;
  DepthColormap _colormap = DepthColormap.inferno;
  ImageSourceKind _source = ImageSourceKind.gallery;
  int _threads = 4;
  double _split = 0.5;
  double _emaRetention = 0.0;
  bool _showHazard = true;
  bool _busy = false;

  Uint8List? _imageBytes;
  DepthResult? _result;
  Float32List? _displayDepth;
  HazardAssessment? _hazard;
  String? _status;
  String? _error;

  @override
  void dispose() {
    _engine.dispose();
    super.dispose();
  }

  Future<void> _pickImage() async {
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      final Uint8List bytes;
      switch (_source) {
        case ImageSourceKind.gallery:
          bytes = await _pickFrom(ImageSource.gallery);
        case ImageSourceKind.camera:
          bytes = await _pickFrom(ImageSource.camera);
        case ImageSourceKind.sample:
          bytes = await _makeSampleImageBytes();
      }
      if (!mounted) {
        return;
      }
      setState(() {
        _imageBytes = bytes;
        _result = null;
        _displayDepth = null;
        _hazard = null;
        _status = _source == ImageSourceKind.sample
            ? 'Synthetic sample loaded (drawn shapes, not a photo). '
                'Useful for pipeline checks; depth on it is meaningless.'
            : 'Image loaded. Press "Run depth".';
      });
      _ema.reset();
    } on _PickCancelled {
      // User backed out of the picker; nothing to report.
    } catch (e) {
      if (mounted) {
        setState(() => _error = 'Could not load image: $e');
      }
    } finally {
      if (mounted) {
        setState(() => _busy = false);
      }
    }
  }

  Future<Uint8List> _pickFrom(ImageSource source) async {
    final XFile? file = await _picker.pickImage(
      source: source,
      maxWidth: 1600,
      maxHeight: 1600,
    );
    if (file == null) {
      throw const _PickCancelled();
    }
    return file.readAsBytes();
  }

  Future<void> _runDepth() async {
    final Uint8List? bytes = _imageBytes;
    if (bytes == null) {
      setState(() => _error = 'Load an image first.');
      return;
    }
    setState(() {
      _busy = true;
      _error = null;
      _status = 'Loading ${_variant.label} model and running inference...';
    });
    try {
      await _engine.load(_variant, threads: _threads);
      final Float32List input =
          await DepthPreprocessor.fromImageBytes(bytes);
      final DepthResult result = await _engine.run(input);
      _ema.retention = _emaRetention;
      final Float32List smoothed =
          _ema.update(result.normalizedInverseDepth);
      final HazardAssessment hazard =
          assessHazard(smoothed, result.width, result.height);
      if (!mounted) {
        return;
      }
      setState(() {
        _result = result;
        _displayDepth = smoothed;
        _hazard = hazard;
        _status = '${_variant.label} inference: '
            '${result.inferenceMs.toStringAsFixed(1)} ms '
            '(session only, $_threads threads, CPU). '
            'Relative inverse depth — brighter = nearer, no metric scale.';
      });
    } on DepthEngineException catch (e) {
      if (mounted) {
        setState(() {
          _error = e.message;
          _status = null;
        });
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _error = 'Inference failed: $e';
          _status = null;
        });
      }
    } finally {
      if (mounted) {
        setState(() => _busy = false);
      }
    }
  }

  void _onVariantChanged(ModelVariant variant) {
    setState(() {
      _variant = variant;
      _result = null;
      _displayDepth = null;
      _hazard = null;
      _status = '${variant.label} selected. ${variant.description}';
    });
    _ema.reset();
  }

  Future<void> _openBenchmark() async {
    await Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (BuildContext context) => BenchmarkScreen(
          engine: _engine,
          initialVariant: _variant,
          initialThreads: _threads,
        ),
      ),
    );
    // The benchmark may have loaded a different variant into the shared
    // engine; the next "Run depth" reloads the selected one as needed.
    if (mounted) {
      setState(() {
        _status = 'Back from benchmark. Selected variant: ${_variant.label}.';
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Scaffold(
      appBar: AppBar(
        title: const Text('EdgeDepth'),
        actions: <Widget>[
          IconButton(
            icon: const Icon(Icons.speed),
            tooltip: 'Run benchmark',
            onPressed: _busy ? null : _openBenchmark,
          ),
        ],
      ),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.all(16),
          children: <Widget>[
            Text(
              'Mobile monocular depth & compression benchmark',
              style: theme.textTheme.titleMedium,
            ),
            const SizedBox(height: 4),
            Text(
              'Depth-Anything-V2-Small (ONNX) on-device. Output is '
              'affine-invariant relative inverse depth — not meters.',
              style: theme.textTheme.bodySmall,
            ),
            const SizedBox(height: 16),
            DepthSplitView(
              originalImageBytes: _imageBytes,
              normalizedInverseDepth: _displayDepth,
              depthWidth: _result?.width ?? 0,
              depthHeight: _result?.height ?? 0,
              colormap: _colormap,
              split: _split,
              onSplitChanged: (double v) => setState(() => _split = v),
              hazard: _hazard,
              showHazard: _showHazard,
            ),
            const SizedBox(height: 8),
            Row(
              children: <Widget>[
                const Icon(Icons.compare, size: 18),
                Expanded(
                  child: Slider(
                    value: _split,
                    onChanged: (double v) => setState(() => _split = v),
                  ),
                ),
                Text('${(_split * 100).round()}% original'),
              ],
            ),
            if (_showHazard && _hazard != null) ...<Widget>[
              const SizedBox(height: 4),
              _HazardBanner(assessment: _hazard!),
            ],
            const SizedBox(height: 16),
            Text('Model variant', style: theme.textTheme.labelLarge),
            const SizedBox(height: 8),
            SegmentedButton<ModelVariant>(
              segments: ModelVariant.values
                  .map(
                    (ModelVariant v) => ButtonSegment<ModelVariant>(
                      value: v,
                      label: Text(v.label),
                    ),
                  )
                  .toList(growable: false),
              selected: <ModelVariant>{_variant},
              onSelectionChanged: _busy
                  ? null
                  : (Set<ModelVariant> s) => _onVariantChanged(s.first),
            ),
            const SizedBox(height: 16),
            Text('Image source', style: theme.textTheme.labelLarge),
            const SizedBox(height: 8),
            SegmentedButton<ImageSourceKind>(
              segments: ImageSourceKind.values
                  .map(
                    (ImageSourceKind s) => ButtonSegment<ImageSourceKind>(
                      value: s,
                      label: Text(s.label),
                    ),
                  )
                  .toList(growable: false),
              selected: <ImageSourceKind>{_source},
              onSelectionChanged: _busy
                  ? null
                  : (Set<ImageSourceKind> s) =>
                      setState(() => _source = s.first),
            ),
            const SizedBox(height: 12),
            Row(
              children: <Widget>[
                Expanded(
                  child: FilledButton.tonalIcon(
                    onPressed: _busy ? null : _pickImage,
                    icon: const Icon(Icons.image_outlined),
                    label: Text('Load ${_source.label.toLowerCase()} image'),
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: FilledButton.icon(
                    onPressed: _busy ? null : _runDepth,
                    icon: const Icon(Icons.play_arrow),
                    label: const Text('Run depth'),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 20),
            Text('Colormap', style: theme.textTheme.labelLarge),
            const SizedBox(height: 8),
            SegmentedButton<DepthColormap>(
              segments: DepthColormap.values
                  .map(
                    (DepthColormap c) => ButtonSegment<DepthColormap>(
                      value: c,
                      label: Text(c.label),
                    ),
                  )
                  .toList(growable: false),
              selected: <DepthColormap>{_colormap},
              onSelectionChanged: (Set<DepthColormap> s) =>
                  setState(() => _colormap = s.first),
            ),
            const SizedBox(height: 16),
            Row(
              children: <Widget>[
                Expanded(
                  child: Text(
                    'EMA smoothing (retention)',
                    style: theme.textTheme.labelLarge,
                  ),
                ),
                Text(_emaRetention.toStringAsFixed(2)),
              ],
            ),
            Slider(
              value: _emaRetention,
              min: 0.0,
              max: 0.95,
              divisions: 19,
              label: _emaRetention.toStringAsFixed(2),
              onChanged: (double v) {
                setState(() => _emaRetention = v);
                _ema.retention = v;
              },
            ),
            Text(
              'Blends successive depth maps to reduce flicker. On a still '
              'image it only matters across repeated runs; it is reset '
              'when the image or model changes.',
              style: theme.textTheme.bodySmall,
            ),
            const SizedBox(height: 8),
            SwitchListTile(
              contentPadding: EdgeInsets.zero,
              title: const Text('Hazard overlay (relative near-field)'),
              subtitle: const Text(
                'Lower-center ROI vs frame depth percentiles. '
                'Heuristic only — never a distance in meters.',
              ),
              value: _showHazard,
              onChanged: (bool v) => setState(() => _showHazard = v),
            ),
            const SizedBox(height: 8),
            Row(
              children: <Widget>[
                Expanded(
                  child: Text(
                    'CPU threads',
                    style: theme.textTheme.labelLarge,
                  ),
                ),
                SegmentedButton<int>(
                  segments: const <ButtonSegment<int>>[
                    ButtonSegment<int>(value: 1, label: Text('1')),
                    ButtonSegment<int>(value: 2, label: Text('2')),
                    ButtonSegment<int>(value: 4, label: Text('4')),
                  ],
                  selected: <int>{_threads},
                  onSelectionChanged: _busy
                      ? null
                      : (Set<int> s) => setState(() => _threads = s.first),
                ),
              ],
            ),
            const SizedBox(height: 20),
            if (_busy) const LinearProgressIndicator(),
            if (_status != null) ...<Widget>[
              const SizedBox(height: 12),
              Text(_status!, style: theme.textTheme.bodyMedium),
            ],
            if (_error != null) ...<Widget>[
              const SizedBox(height: 12),
              DecoratedBox(
                decoration: BoxDecoration(
                  color: theme.colorScheme.errorContainer,
                  borderRadius: BorderRadius.circular(12),
                ),
                child: Padding(
                  padding: const EdgeInsets.all(12),
                  child: Text(
                    _error!,
                    style: TextStyle(
                      color: theme.colorScheme.onErrorContainer,
                    ),
                  ),
                ),
              ),
            ],
            const SizedBox(height: 24),
            OutlinedButton.icon(
              onPressed: _busy ? null : _openBenchmark,
              icon: const Icon(Icons.speed),
              label: const Text('Open benchmark screen'),
            ),
          ],
        ),
      ),
    );
  }
}

class _HazardBanner extends StatelessWidget {
  const _HazardBanner({required this.assessment});

  final HazardAssessment assessment;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final Color color = switch (assessment.level) {
      HazardLevel.none => Colors.green,
      HazardLevel.watch => Colors.orange,
      HazardLevel.near => Colors.red,
    };
    return DecoratedBox(
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.12),
        border: Border.all(color: color),
        borderRadius: BorderRadius.circular(12),
      ),
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Row(
          children: <Widget>[
            Icon(Icons.warning_amber_outlined, color: color),
            const SizedBox(width: 8),
            Expanded(
              child: Text(
                '${assessment.message}. '
                '${(assessment.nearFraction * 100).toStringAsFixed(0)}% of '
                'the lower-center region is among this frame\'s nearest '
                'pixels (relative depth only).',
                style: theme.textTheme.bodySmall,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _PickCancelled implements Exception {
  const _PickCancelled();
}

/// Draws a simple synthetic "scene" (sky, ground, blocks) and returns it
/// as PNG bytes. Lets the whole pipeline be exercised before any photo
/// is picked; clearly labelled synthetic in the UI.
Future<Uint8List> _makeSampleImageBytes() async {
  const double width = 640;
  const double height = 480;
  final ui.PictureRecorder recorder = ui.PictureRecorder();
  final Canvas canvas = Canvas(recorder);

  final Paint sky = Paint()
    ..shader = ui.Gradient.linear(
      const Offset(0, 0),
      const Offset(0, height * 0.6),
      <Color>[const Color(0xFF87B5D6), const Color(0xFFD9E8F2)],
    );
  canvas.drawRect(const Rect.fromLTWH(0, 0, width, height * 0.6), sky);

  final Paint ground = Paint()..color = const Color(0xFF7A8B6F);
  canvas.drawRect(
    const Rect.fromLTWH(0, height * 0.6, width, height * 0.4),
    ground,
  );

  final Paint farBlock = Paint()..color = const Color(0xFF9AA5B1);
  canvas.drawRect(
    const Rect.fromLTWH(width * 0.08, height * 0.30, 90, height * 0.30),
    farBlock,
  );
  canvas.drawRect(
    const Rect.fromLTWH(width * 0.72, height * 0.24, 110, height * 0.36),
    farBlock,
  );

  final Paint nearBlock = Paint()..color = const Color(0xFF5B4A68);
  canvas.drawRect(
    const Rect.fromLTWH(width * 0.40, height * 0.45, 130, height * 0.40),
    nearBlock,
  );

  final Paint sun = Paint()..color = const Color(0xFFF2C14E);
  canvas.drawCircle(const Offset(width * 0.85, height * 0.14), 34, sun);

  final ui.Picture picture = recorder.endRecording();
  final ui.Image image = await picture.toImage(width.toInt(), height.toInt());
  try {
    final ByteData? data =
        await image.toByteData(format: ui.ImageByteFormat.png);
    if (data == null) {
      throw const DepthEngineException('Could not create sample image.');
    }
    return data.buffer.asUint8List();
  } finally {
    image.dispose();
    picture.dispose();
  }
}
