import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../services/depth_engine.dart';
import '../utils/benchmark_logger.dart';
import '../utils/model_variant.dart';

/// On-device latency benchmark.
///
/// Protocol (matching the desktop pipeline): at least 5 warmup runs,
/// then at least 30 timed runs, fixed 392x392 input, inference-only
/// timing (ONNX Runtime session execution; decode/pre/post excluded).
/// Defaults are 10 warmup / 50 timed. Results export as JSON matching
/// the repo's `results/snapdragon_695.json` schema, or as CSV.
class BenchmarkScreen extends StatefulWidget {
  const BenchmarkScreen({
    super.key,
    required this.engine,
    required this.initialVariant,
    required this.initialThreads,
  });

  /// Shared with the home screen so only one session exists at a time.
  final OnnxDepthEngine engine;
  final ModelVariant initialVariant;
  final int initialThreads;

  @override
  State<BenchmarkScreen> createState() => _BenchmarkScreenState();
}

class _BenchmarkScreenState extends State<BenchmarkScreen> {
  late ModelVariant _variant;
  late int _threads;
  int _warmupRuns = 10;
  int _timedRuns = 50;

  final TextEditingController _deviceController =
      TextEditingController(text: 'Snapdragon 695 phone (edit model name)');
  final TextEditingController _socController =
      TextEditingController(text: 'Snapdragon 695');
  final TextEditingController _ramController =
      TextEditingController(text: '6');
  final TextEditingController _androidController =
      TextEditingController(text: '');
  final TextEditingController _notesController = TextEditingController();

  bool _running = false;
  bool _cancelRequested = false;
  int _completedRuns = 0;
  String? _status;
  String? _error;
  BenchmarkRecord? _record;

  @override
  void initState() {
    super.initState();
    _variant = widget.initialVariant;
    _threads = widget.initialThreads;
  }

  @override
  void dispose() {
    _deviceController.dispose();
    _socController.dispose();
    _ramController.dispose();
    _androidController.dispose();
    _notesController.dispose();
    super.dispose();
  }

  Future<void> _runBenchmark() async {
    setState(() {
      _running = true;
      _cancelRequested = false;
      _completedRuns = 0;
      _error = null;
      _record = null;
      _status = 'Loading ${_variant.label} model...';
    });
    try {
      await widget.engine.load(_variant, threads: _threads);
      final Float32List input = DepthPreprocessor.syntheticInput();

      for (int i = 0; i < _warmupRuns; i++) {
        if (_cancelRequested) {
          throw const _BenchmarkCancelled();
        }
        await widget.engine.runInference(input);
        if (mounted) {
          setState(() {
            _status = 'Warmup ${i + 1}/$_warmupRuns';
          });
        }
      }

      final List<double> latencies = <double>[];
      for (int i = 0; i < _timedRuns; i++) {
        if (_cancelRequested) {
          throw const _BenchmarkCancelled();
        }
        final RawDepthOutput output =
            await widget.engine.runInference(input);
        latencies.add(output.inferenceMs);
        if (mounted) {
          setState(() {
            _completedRuns = latencies.length;
            _status = 'Timed run ${i + 1}/$_timedRuns — '
                'last ${output.inferenceMs.toStringAsFixed(1)} ms';
          });
        }
      }

      final BenchmarkRecord record = BenchmarkRecord(
        date: DateTime.now(),
        device: _deviceController.text.trim(),
        soc: _socController.text.trim(),
        ramGb: double.tryParse(_ramController.text.trim()) ?? 0,
        androidVersion: _androidController.text.trim(),
        variant: _variant,
        inputWidth: depthInputSize,
        inputHeight: depthInputSize,
        threads: _threads,
        executionProvider: 'CPU',
        warmupRuns: _warmupRuns,
        rawLatenciesMs: latencies,
        notes: _notesController.text.trim(),
      );
      if (!mounted) {
        return;
      }
      setState(() {
        _record = record;
        _status = 'Done. Copy the JSON into results/snapdragon_695.json '
            '(one record per variant/thread setting).';
      });
    } on _BenchmarkCancelled {
      if (mounted) {
        setState(() {
          _status = 'Benchmark cancelled. No record exported — partial '
              'runs are discarded so numbers stay honest.';
        });
      }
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
          _error = 'Benchmark failed: $e';
          _status = null;
        });
      }
    } finally {
      if (mounted) {
        setState(() => _running = false);
      }
    }
  }

  Future<void> _copyToClipboard(String label, String text) async {
    await Clipboard.setData(ClipboardData(text: text));
    if (!mounted) {
      return;
    }
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(content: Text('$label copied to clipboard')),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final BenchmarkRecord? record = _record;
    final bool protocolWarning = _warmupRuns < 5 || _timedRuns < 30;
    return Scaffold(
      appBar: AppBar(title: const Text('Benchmark')),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.all(16),
          children: <Widget>[
            Text(
              'Protocol: >=5 warmup, >=30 timed, 392x392 fixed synthetic '
              'input, inference-only timing (session execution). '
              'Let the phone cool, close other apps, battery >50%, '
              'repeat 3x and report the median run.',
              style: theme.textTheme.bodySmall,
            ),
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
              onSelectionChanged: _running
                  ? null
                  : (Set<ModelVariant> s) =>
                      setState(() => _variant = s.first),
            ),
            const SizedBox(height: 16),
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
                  onSelectionChanged: _running
                      ? null
                      : (Set<int> s) => setState(() => _threads = s.first),
                ),
              ],
            ),
            const SizedBox(height: 8),
            _StepperRow(
              label: 'Warmup runs',
              value: _warmupRuns,
              min: 0,
              max: 50,
              enabled: !_running,
              onChanged: (int v) => setState(() => _warmupRuns = v),
            ),
            _StepperRow(
              label: 'Timed runs',
              value: _timedRuns,
              min: 1,
              max: 500,
              step: 10,
              enabled: !_running,
              onChanged: (int v) => setState(() => _timedRuns = v),
            ),
            if (protocolWarning) ...<Widget>[
              const SizedBox(height: 8),
              DecoratedBox(
                decoration: BoxDecoration(
                  color: theme.colorScheme.errorContainer,
                  borderRadius: BorderRadius.circular(12),
                ),
                child: Padding(
                  padding: const EdgeInsets.all(12),
                  child: Text(
                    'Below protocol minimum (>=5 warmup, >=30 timed). '
                    'Numbers from this run should not be published as '
                    'benchmark results.',
                    style: TextStyle(
                      color: theme.colorScheme.onErrorContainer,
                    ),
                  ),
                ),
              ),
            ],
            const SizedBox(height: 20),
            Text('Device (recorded in JSON)', style: theme.textTheme.labelLarge),
            const SizedBox(height: 8),
            TextField(
              controller: _deviceController,
              enabled: !_running,
              decoration: const InputDecoration(
                labelText: 'Device model',
                border: OutlineInputBorder(),
              ),
            ),
            const SizedBox(height: 12),
            Row(
              children: <Widget>[
                Expanded(
                  flex: 2,
                  child: TextField(
                    controller: _socController,
                    enabled: !_running,
                    decoration: const InputDecoration(
                      labelText: 'SoC',
                      border: OutlineInputBorder(),
                    ),
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: TextField(
                    controller: _ramController,
                    enabled: !_running,
                    keyboardType:
                        const TextInputType.numberWithOptions(decimal: true),
                    decoration: const InputDecoration(
                      labelText: 'RAM (GB)',
                      border: OutlineInputBorder(),
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 12),
            TextField(
              controller: _androidController,
              enabled: !_running,
              decoration: const InputDecoration(
                labelText: 'Android version (e.g. 14)',
                border: OutlineInputBorder(),
              ),
            ),
            const SizedBox(height: 12),
            TextField(
              controller: _notesController,
              enabled: !_running,
              decoration: const InputDecoration(
                labelText: 'Notes (thermal state, repeat #...)',
                border: OutlineInputBorder(),
              ),
            ),
            const SizedBox(height: 20),
            if (_running) ...<Widget>[
              LinearProgressIndicator(
                value: _timedRuns == 0
                    ? null
                    : _completedRuns / _timedRuns,
              ),
              const SizedBox(height: 12),
            ],
            Row(
              children: <Widget>[
                Expanded(
                  child: FilledButton.icon(
                    onPressed: _running ? null : _runBenchmark,
                    icon: const Icon(Icons.speed),
                    label: const Text('Run benchmark'),
                  ),
                ),
                if (_running) ...<Widget>[
                  const SizedBox(width: 12),
                  OutlinedButton(
                    onPressed: () =>
                        setState(() => _cancelRequested = true),
                    child: const Text('Cancel'),
                  ),
                ],
              ],
            ),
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
            if (record != null) ...<Widget>[
              const SizedBox(height: 20),
              Text('Results', style: theme.textTheme.titleMedium),
              const SizedBox(height: 8),
              _StatsTable(record: record),
              const SizedBox(height: 16),
              Row(
                children: <Widget>[
                  Expanded(
                    child: FilledButton.tonalIcon(
                      onPressed: () =>
                          _copyToClipboard('JSON', record.toPrettyJson()),
                      icon: const Icon(Icons.copy),
                      label: const Text('Copy JSON'),
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: OutlinedButton.icon(
                      onPressed: () =>
                          _copyToClipboard('CSV', record.toCsv()),
                      icon: const Icon(Icons.table_chart_outlined),
                      label: const Text('Copy CSV'),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              Text(
                'Paste the JSON into results/snapdragon_695.json in the '
                'repo (or send it to yourself and save it there). '
                'FPS here is inference-only, not camera FPS.',
                style: theme.textTheme.bodySmall,
              ),
              const SizedBox(height: 12),
              DecoratedBox(
                decoration: BoxDecoration(
                  color: theme.colorScheme.surfaceContainerHighest,
                  borderRadius: BorderRadius.circular(12),
                ),
                child: Padding(
                  padding: const EdgeInsets.all(12),
                  child: SelectableText(
                    record.toPrettyJson(),
                    style: const TextStyle(
                      fontFamily: 'monospace',
                      fontSize: 12,
                    ),
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

class _StatsTable extends StatelessWidget {
  const _StatsTable({required this.record});

  final BenchmarkRecord record;

  @override
  Widget build(BuildContext context) {
    final LatencyStats s = record.stats;
    String ms(double v) => '${v.toStringAsFixed(2)} ms';
    final List<(String, String)> rows = <(String, String)>[
      ('Variant / threads', '${record.variant.label} / ${record.threads}'),
      ('Warmup / timed runs', '${record.warmupRuns} / ${record.timedRuns}'),
      ('Mean latency', ms(s.meanMs)),
      ('Std deviation', ms(s.stdMs)),
      ('p50 latency', ms(s.p50Ms)),
      ('p95 latency', ms(s.p95Ms)),
      ('Min / max', '${ms(s.minMs)} / ${ms(s.maxMs)}'),
      ('FPS (inference-only)', s.fpsMean.toStringAsFixed(2)),
    ];
    return Table(
      columnWidths: const <int, TableColumnWidth>{
        0: FlexColumnWidth(1.2),
        1: FlexColumnWidth(1.0),
      },
      children: rows
          .map(
            ((String, String) row) => TableRow(
              children: <Widget>[
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 4),
                  child: Text(row.$1),
                ),
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 4),
                  child: Text(
                    row.$2,
                    style: const TextStyle(fontWeight: FontWeight.w600),
                  ),
                ),
              ],
            ),
          )
          .toList(growable: false),
    );
  }
}

class _StepperRow extends StatelessWidget {
  const _StepperRow({
    required this.label,
    required this.value,
    required this.min,
    required this.max,
    required this.enabled,
    required this.onChanged,
    this.step = 1,
  });

  final String label;
  final int value;
  final int min;
  final int max;
  final int step;
  final bool enabled;
  final ValueChanged<int> onChanged;

  @override
  Widget build(BuildContext context) {
    return Row(
      children: <Widget>[
        Expanded(child: Text(label)),
        IconButton(
          icon: const Icon(Icons.remove_circle_outline),
          onPressed: enabled && value > min
              ? () => onChanged((value - step).clamp(min, max))
              : null,
        ),
        SizedBox(
          width: 48,
          child: Text(
            value.toString(),
            textAlign: TextAlign.center,
            style: const TextStyle(fontWeight: FontWeight.w600),
          ),
        ),
        IconButton(
          icon: const Icon(Icons.add_circle_outline),
          onPressed: enabled && value < max
              ? () => onChanged((value + step).clamp(min, max))
              : null,
        ),
      ],
    );
  }
}

class _BenchmarkCancelled implements Exception {
  const _BenchmarkCancelled();
}
