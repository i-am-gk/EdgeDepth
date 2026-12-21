import 'dart:typed_data';

/// Exponential moving average (EMA) smoothing for depth maps.
///
/// Intended for successive frames (e.g. repeated camera captures), where
/// per-frame depth flicker is distracting. For a single still image it
/// has no effect on the first frame; repeated runs on the same image
/// simply converge to the same map.
///
/// [retention] is how much of the previous map is kept:
/// `smoothed = retention * previous + (1 - retention) * current`.
/// 0.0 = no smoothing (always the current frame),
/// 0.9 = heavy smoothing (slow to react, very stable).
class EmaSmoother {
  EmaSmoother({double retention = 0.0})
      : _retention = retention.clamp(0.0, 0.95);

  double _retention;
  Float32List? _state;

  double get retention => _retention;

  set retention(double value) {
    _retention = value.clamp(0.0, 0.95);
  }

  bool get hasState => _state != null;

  /// Drops the remembered frame. Call when the image or model changes,
  /// otherwise the next map would blend two unrelated scenes.
  void reset() {
    _state = null;
  }

  /// Feeds [current] (normalized depth, row-major) and returns the
  /// smoothed map. The returned list is a copy; mutating it does not
  /// affect the smoother's internal state.
  ///
  /// If the frame size changed since the previous call, the state is
  /// reset automatically and [current] is returned unsmoothed.
  Float32List update(Float32List current) {
    final Float32List? previous = _state;
    if (previous == null ||
        previous.length != current.length ||
        _retention == 0.0) {
      _state = Float32List.fromList(current);
      return Float32List.fromList(current);
    }
    final double keep = _retention;
    final double take = 1.0 - keep;
    final Float32List next = Float32List(current.length);
    for (int i = 0; i < current.length; i++) {
      next[i] = keep * previous[i] + take * current[i];
    }
    _state = Float32List.fromList(next);
    return next;
  }
}
