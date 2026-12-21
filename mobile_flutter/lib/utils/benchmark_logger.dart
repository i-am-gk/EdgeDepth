import 'dart:convert';
import 'dart:math' as math;

import 'model_variant.dart';

/// Latency statistics for one benchmark run. All times are milliseconds
/// of ONNX Runtime session execution only (image decode / preprocessing
/// / postprocessing are excluded; see DepthEngine).
class LatencyStats {
  const LatencyStats({
    required this.count,
    required this.meanMs,
    required this.stdMs,
    required this.p50Ms,
    required this.p95Ms,
    required this.minMs,
    required this.maxMs,
  });

  factory LatencyStats.fromSamples(List<double> samplesMs) {
    if (samplesMs.isEmpty) {
      return const LatencyStats(
        count: 0,
        meanMs: 0.0,
        stdMs: 0.0,
        p50Ms: 0.0,
        p95Ms: 0.0,
        minMs: 0.0,
        maxMs: 0.0,
      );
    }
    final List<double> sorted = List<double>.of(samplesMs)..sort();
    final double mean =
        sorted.reduce((double a, double b) => a + b) / sorted.length;
    double squaredSum = 0.0;
    for (final double v in sorted) {
      final double d = v - mean;
      squaredSum += d * d;
    }
    // Population standard deviation (the timed runs are the full
    // population of interest, not a sample of a larger one).
    final double std = math.sqrt(squaredSum / sorted.length);
    return LatencyStats(
      count: sorted.length,
      meanMs: mean,
      stdMs: std,
      p50Ms: _percentile(sorted, 0.50),
      p95Ms: _percentile(sorted, 0.95),
      minMs: sorted.first,
      maxMs: sorted.last,
    );
  }

  final int count;
  final double meanMs;
  final double stdMs;
  final double p50Ms;
  final double p95Ms;
  final double minMs;
  final double maxMs;

  /// Throughput implied by the mean latency. This is inference-only FPS,
  /// not end-to-end camera FPS.
  double get fpsMean => meanMs <= 0 ? 0.0 : 1000.0 / meanMs;

  Map<String, Object?> toJson() {
    return <String, Object?>{
      'mean': _round3(meanMs),
      'std': _round3(stdMs),
      'p50': _round3(p50Ms),
      'p95': _round3(p95Ms),
      'min': _round3(minMs),
      'max': _round3(maxMs),
    };
  }

  static double _percentile(List<double> sorted, double q) {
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
}

double _round3(double v) => (v * 1000).round() / 1000.0;

/// One complete, exportable benchmark record.
///
/// The JSON shape produced by [toJson] is the `results/snapdragon_695.json`
/// schema for the repo. One file holds one record (one model variant, one
/// thread setting); run the benchmark once per variant and either keep
/// per-variant files (e.g. `snapdragon_695_fp32.json`) or combine records
/// into a JSON list by hand. See MOBILE_BENCHMARK.md at the repo root.
class BenchmarkRecord {
  BenchmarkRecord({
    required this.date,
    required this.device,
    required this.soc,
    required this.ramGb,
    required this.androidVersion,
    required this.variant,
    required this.inputWidth,
    required this.inputHeight,
    required this.threads,
    required this.executionProvider,
    required this.warmupRuns,
    required this.rawLatenciesMs,
    this.notes = '',
  }) : stats = LatencyStats.fromSamples(rawLatenciesMs);

  /// When the benchmark finished (local time on the phone).
  final DateTime date;

  /// Phone model name as entered by the user, e.g. the exact handset.
  final String device;

  /// SoC name, e.g. "Snapdragon 695".
  final String soc;

  /// Device RAM in GB, e.g. 6.
  final double ramGb;

  /// Android version string as entered by the user, e.g. "14".
  final String androidVersion;

  final ModelVariant variant;
  final int inputWidth;
  final int inputHeight;

  /// ONNX Runtime intra-op thread count used for the session.
  final int threads;

  /// Execution provider label, e.g. "CPU". Record what actually ran;
  /// do not claim GPU/NPU unless that provider was really selected.
  final String executionProvider;

  final int warmupRuns;

  /// Per-run inference latencies in milliseconds, in run order.
  final List<double> rawLatenciesMs;

  final String notes;

  final LatencyStats stats;

  int get timedRuns => rawLatenciesMs.length;

  Map<String, Object?> toJson() {
    return <String, Object?>{
      'schema_version': 1,
      'benchmark': 'edgedepth-mobile',
      'date_iso8601': date.toIso8601String(),
      'device': device,
      'soc': soc,
      'ram_gb': ramGb,
      'android_version': androidVersion,
      'model': <String, Object?>{
        'name': 'Depth-Anything-V2-Small',
        'variant': variant.label,
        'file': variant.fileName,
        'depth_type': 'affine-invariant relative inverse depth (not metric)',
      },
      'input_size': <int>[inputWidth, inputHeight],
      'threads': threads,
      'execution_provider': executionProvider,
      'warmup_runs': warmupRuns,
      'timed_runs': timedRuns,
      'latency_ms': stats.toJson(),
      'fps_mean': _round3(stats.fpsMean),
      'raw_latencies_ms':
          rawLatenciesMs.map(_round3).toList(growable: false),
      'notes': notes,
    };
  }

  /// Pretty-printed JSON, ready to copy into `results/snapdragon_695.json`.
  String toPrettyJson() {
    return const JsonEncoder.withIndent('  ').convert(toJson());
  }

  /// One header row + one data row, for spreadsheet comparison.
  String toCsv() {
    final List<String> header = <String>[
      'date_iso8601',
      'device',
      'soc',
      'ram_gb',
      'android_version',
      'model_variant',
      'input_width',
      'input_height',
      'threads',
      'execution_provider',
      'warmup_runs',
      'timed_runs',
      'latency_mean_ms',
      'latency_std_ms',
      'latency_p50_ms',
      'latency_p95_ms',
      'latency_min_ms',
      'latency_max_ms',
      'fps_mean',
    ];
    final List<String> row = <String>[
      date.toIso8601String(),
      device,
      soc,
      ramGb.toString(),
      androidVersion,
      variant.label,
      inputWidth.toString(),
      inputHeight.toString(),
      threads.toString(),
      executionProvider,
      warmupRuns.toString(),
      timedRuns.toString(),
      _round3(stats.meanMs).toString(),
      _round3(stats.stdMs).toString(),
      _round3(stats.p50Ms).toString(),
      _round3(stats.p95Ms).toString(),
      _round3(stats.minMs).toString(),
      _round3(stats.maxMs).toString(),
      _round3(stats.fpsMean).toString(),
    ];
    return '${header.join(',')}\n${row.map(_csvEscape).join(',')}\n';
  }

  static String _csvEscape(String value) {
    if (value.contains(',') || value.contains('"') || value.contains('\n')) {
      return '"${value.replaceAll('"', '""')}"';
    }
    return value;
  }
}
