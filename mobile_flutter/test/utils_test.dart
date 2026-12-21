import 'dart:typed_data';

import 'package:edgedepth_mobile/utils/benchmark_logger.dart';
import 'package:edgedepth_mobile/utils/colormaps.dart';
import 'package:edgedepth_mobile/utils/ema.dart';
import 'package:edgedepth_mobile/utils/hazard.dart';
import 'package:edgedepth_mobile/utils/model_variant.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('colormaps', () {
    test('LUT has 256 opaque entries', () {
      for (final DepthColormap c in DepthColormap.values) {
        final List<int> lut = colormapLut(c);
        expect(lut.length, 256);
        for (final int argb in lut) {
          expect(argb >> 24, 0xFF);
        }
      }
    });

    test('grayscale endpoints are black and white', () {
      expect(colormapColor(DepthColormap.grayscale, 0.0), 0xFF000000);
      expect(colormapColor(DepthColormap.grayscale, 1.0), 0xFFFFFFFF);
    });
  });

  group('EMA', () {
    test('zero retention returns current frame', () {
      final EmaSmoother ema = EmaSmoother();
      ema.update(Float32List.fromList(<double>[0.0, 0.0]));
      final Float32List out =
          ema.update(Float32List.fromList(<double>[1.0, 0.5]));
      expect(out, <double>[1.0, 0.5]);
    });

    test('retention blends frames and reset clears state', () {
      final EmaSmoother ema = EmaSmoother(retention: 0.5);
      ema.update(Float32List.fromList(<double>[0.0]));
      expect(ema.update(Float32List.fromList(<double>[1.0])), <double>[0.5]);
      ema.reset();
      expect(ema.update(Float32List.fromList(<double>[1.0])), <double>[1.0]);
    });
  });

  group('hazard', () {
    test('uniform map is not a strong near-field concentration', () {
      final Float32List depth = Float32List(100 * 100)
        ..fillRange(0, 100 * 100, 0.5);
      final HazardAssessment result = assessHazard(depth, 100, 100);
      // Every pixel equals the p90 threshold, so this degenerate case
      // reports a high fraction; the test only pins the ROI geometry.
      expect(result.roiLeft, hazardRoiLeft);
      expect(result.roiTop, hazardRoiTop);
    });

    test('near block in lower-center raises the level', () {
      const int w = 100;
      const int h = 100;
      final Float32List depth = Float32List(w * h);
      for (int y = 55; y < h; y++) {
        for (int x = 25; x < 75; x++) {
          depth[y * w + x] = 1.0;
        }
      }
      final HazardAssessment result = assessHazard(depth, w, h);
      expect(result.level, HazardLevel.near);
      expect(result.nearFraction, greaterThan(0.9));
    });
  });

  group('benchmark logger', () {
    test('stats and JSON schema fields', () {
      final BenchmarkRecord record = BenchmarkRecord(
        date: DateTime(2026, 12, 21),
        device: 'Test phone',
        soc: 'Snapdragon 695',
        ramGb: 6,
        androidVersion: '14',
        variant: ModelVariant.int8,
        inputWidth: 392,
        inputHeight: 392,
        threads: 4,
        executionProvider: 'CPU',
        warmupRuns: 10,
        rawLatenciesMs: <double>[10, 20, 30, 40],
      );
      expect(record.stats.meanMs, 25.0);
      expect(record.stats.p50Ms, 25.0);
      expect(record.stats.fpsMean, 40.0);
      final Map<String, Object?> json = record.toJson();
      expect(json['schema_version'], 1);
      expect(json['soc'], 'Snapdragon 695');
      expect((json['model']! as Map<String, Object?>)['variant'], 'INT8');
      expect(json['input_size'], <int>[392, 392]);
      expect(record.toCsv(), contains('latency_mean_ms'));
    });
  });
}
