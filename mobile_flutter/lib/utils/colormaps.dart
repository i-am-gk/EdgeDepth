import 'dart:math' as math;

/// Colormaps for visualizing normalized relative inverse depth.
///
/// Convention used across EdgeDepth: normalized value 1.0 = nearest
/// (largest inverse depth), 0.0 = farthest. With Inferno/Viridis the
/// bright end therefore marks near-field regions.
enum DepthColormap {
  inferno('Inferno'),
  viridis('Viridis'),
  grayscale('Grayscale');

  const DepthColormap(this.label);

  final String label;
}

/// One RGB anchor stop of a colormap, at position [t] in [0, 1].
class _Stop {
  const _Stop(this.t, this.r, this.g, this.b);

  final double t;
  final int r;
  final int g;
  final int b;
}

// Anchor stops sampled from the matplotlib Inferno / Viridis colormaps.
// These are approximations of the full 256-entry matplotlib tables,
// interpolated linearly; they are visually equivalent for depth display
// but are not a bit-exact copy of matplotlib's tables.
const List<_Stop> _infernoStops = <_Stop>[
  _Stop(0.00, 0, 0, 4),
  _Stop(0.13, 40, 11, 84),
  _Stop(0.25, 87, 16, 110),
  _Stop(0.38, 125, 28, 106),
  _Stop(0.50, 165, 44, 96),
  _Stop(0.63, 205, 68, 71),
  _Stop(0.75, 237, 105, 37),
  _Stop(0.88, 251, 165, 10),
  _Stop(1.00, 252, 255, 164),
];

const List<_Stop> _viridisStops = <_Stop>[
  _Stop(0.00, 68, 1, 84),
  _Stop(0.13, 72, 35, 116),
  _Stop(0.25, 64, 67, 135),
  _Stop(0.38, 49, 104, 142),
  _Stop(0.50, 38, 130, 142),
  _Stop(0.63, 31, 158, 137),
  _Stop(0.75, 53, 183, 121),
  _Stop(0.88, 109, 206, 89),
  _Stop(0.94, 180, 222, 44),
  _Stop(1.00, 253, 231, 37),
];

final Map<DepthColormap, List<int>> _lutCache = <DepthColormap, List<int>>{};

/// Returns a cached 256-entry lookup table of ARGB colors for [colormap].
///
/// Index 0 is the far end, index 255 is the near end.
List<int> colormapLut(DepthColormap colormap) {
  return _lutCache.putIfAbsent(colormap, () => _buildLut(colormap));
}

List<int> _buildLut(DepthColormap colormap) {
  if (colormap == DepthColormap.grayscale) {
    return List<int>.generate(256, (int i) => _argb(i, i, i));
  }
  final List<_Stop> stops =
      colormap == DepthColormap.inferno ? _infernoStops : _viridisStops;
  return List<int>.generate(256, (int i) {
    final double t = i / 255.0;
    return _sampleStops(stops, t);
  });
}

int _sampleStops(List<_Stop> stops, double t) {
  if (t <= stops.first.t) {
    final _Stop s = stops.first;
    return _argb(s.r, s.g, s.b);
  }
  for (int i = 1; i < stops.length; i++) {
    final _Stop hi = stops[i];
    if (t <= hi.t) {
      final _Stop lo = stops[i - 1];
      final double span = math.max(hi.t - lo.t, 1e-9);
      final double f = (t - lo.t) / span;
      return _argb(
        _lerpChannel(lo.r, hi.r, f),
        _lerpChannel(lo.g, hi.g, f),
        _lerpChannel(lo.b, hi.b, f),
      );
    }
  }
  final _Stop s = stops.last;
  return _argb(s.r, s.g, s.b);
}

int _lerpChannel(int a, int b, double f) {
  return (a + (b - a) * f).round().clamp(0, 255);
}

int _argb(int r, int g, int b) {
  return 0xFF000000 | (r << 16) | (g << 8) | b;
}

/// Maps a normalized depth value in [0, 1] to an ARGB color.
///
/// Values outside [0, 1] are clamped; NaN maps to the far end.
int colormapColor(DepthColormap colormap, double t) {
  final double clamped = t.isNaN ? 0.0 : t.clamp(0.0, 1.0);
  final int index = (clamped * 255.0).round();
  return colormapLut(colormap)[index];
}
