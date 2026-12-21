import 'dart:typed_data';

/// Relative near-field hazard heuristic.
///
/// IMPORTANT HONESTY NOTE: Depth-Anything-V2-Small outputs
/// affine-invariant *relative inverse depth*. There is no metric scale,
/// so this code can never say "an obstacle is 1.2 m away". It only
/// answers a relative question: "does the lower-center region of the
/// frame (where a path/floor obstacle would appear) contain a large
/// share of this frame's nearest pixels?"
///
/// Method: take the frame's 90th-percentile normalized inverse depth as
/// the "near" threshold, then measure what fraction of the lower-center
/// region of interest (ROI) is at or above that threshold.
enum HazardLevel {
  /// Little near-field content in the ROI.
  none('No near-field concentration'),

  /// Some near-field content in the ROI; worth attention.
  watch('Near-field content in lower-center region'),

  /// ROI is dominated by the frame's nearest pixels.
  near('Strong near-field concentration — possible close obstacle');

  const HazardLevel(this.message);

  final String message;
}

/// Result of [assessHazard]. All geometry is in normalized frame
/// coordinates (0..1), so the overlay painter can scale it to any size.
class HazardAssessment {
  const HazardAssessment({
    required this.level,
    required this.roiLeft,
    required this.roiTop,
    required this.roiRight,
    required this.roiBottom,
    required this.nearFraction,
    required this.nearThreshold,
  });

  final HazardLevel level;

  /// Region of interest bounds, normalized to [0, 1].
  final double roiLeft;
  final double roiTop;
  final double roiRight;
  final double roiBottom;

  /// Fraction of ROI pixels at/above [nearThreshold], in [0, 1].
  final double nearFraction;

  /// Normalized inverse-depth value used as the "near" cutoff
  /// (the frame's 90th percentile). Relative units only.
  final double nearThreshold;

  String get message => level.message;
}

/// ROI: horizontally centered, lower part of the frame. This matches
/// where ground/path obstacles appear for a forward-facing phone camera;
/// it is a heuristic, not a detector.
const double hazardRoiLeft = 0.25;
const double hazardRoiRight = 0.75;
const double hazardRoiTop = 0.55;
const double hazardRoiBottom = 1.0;

/// Fraction thresholds for [HazardLevel.watch] / [HazardLevel.near].
const double hazardWatchFraction = 0.15;
const double hazardNearFraction = 0.35;

/// Assesses [normalizedInverseDepth] (row-major, [width] x [height],
/// 1.0 = nearest, 0.0 = farthest).
HazardAssessment assessHazard(
  Float32List normalizedInverseDepth,
  int width,
  int height,
) {
  if (width <= 0 || height <= 0 || normalizedInverseDepth.isEmpty) {
    return const HazardAssessment(
      level: HazardLevel.none,
      roiLeft: hazardRoiLeft,
      roiTop: hazardRoiTop,
      roiRight: hazardRoiRight,
      roiBottom: hazardRoiBottom,
      nearFraction: 0.0,
      nearThreshold: 1.0,
    );
  }

  final double threshold = _percentile(normalizedInverseDepth, 0.90);

  final int x0 = (hazardRoiLeft * width).floor().clamp(0, width - 1);
  final int x1 = (hazardRoiRight * width).ceil().clamp(x0 + 1, width);
  final int y0 = (hazardRoiTop * height).floor().clamp(0, height - 1);
  final int y1 = (hazardRoiBottom * height).ceil().clamp(y0 + 1, height);

  int nearCount = 0;
  int total = 0;
  for (int y = y0; y < y1; y++) {
    final int rowOffset = y * width;
    for (int x = x0; x < x1; x++) {
      total++;
      if (normalizedInverseDepth[rowOffset + x] >= threshold) {
        nearCount++;
      }
    }
  }
  final double fraction = total == 0 ? 0.0 : nearCount / total;

  final HazardLevel level;
  if (fraction >= hazardNearFraction) {
    level = HazardLevel.near;
  } else if (fraction >= hazardWatchFraction) {
    level = HazardLevel.watch;
  } else {
    level = HazardLevel.none;
  }

  return HazardAssessment(
    level: level,
    roiLeft: hazardRoiLeft,
    roiTop: hazardRoiTop,
    roiRight: hazardRoiRight,
    roiBottom: hazardRoiBottom,
    nearFraction: fraction,
    nearThreshold: threshold,
  );
}

/// Linear-interpolated percentile of [values] at [q] in [0, 1].
double _percentile(Float32List values, double q) {
  final List<double> sorted = values.map((double v) => v).toList()..sort();
  if (sorted.isEmpty) {
    return 0.0;
  }
  if (sorted.length == 1) {
    return sorted.first;
  }
  final double rank = q.clamp(0.0, 1.0) * (sorted.length - 1);
  final int lo = rank.floor();
  final int hi = rank.ceil();
  if (lo == hi) {
    return sorted[lo];
  }
  final double f = rank - lo;
  return sorted[lo] * (1.0 - f) + sorted[hi] * f;
}
