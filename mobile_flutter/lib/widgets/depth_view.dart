import 'dart:async';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';

import '../utils/colormaps.dart';
import '../utils/hazard.dart';

/// Renders a normalized depth map through a colormap as an image.
///
/// Conversion goes depth values -> RGBA bytes -> [ui.Image] via
/// `decodeImageFromPixels`, so it works for any map size and does not
/// need a per-pixel CustomPainter (which would be far too slow at
/// 392x392). The image is rebuilt only when the depth data or colormap
/// actually changes.
class DepthMapImage extends StatefulWidget {
  const DepthMapImage({
    super.key,
    required this.normalizedInverseDepth,
    required this.width,
    required this.height,
    required this.colormap,
    this.fit = BoxFit.cover,
  });

  final Float32List normalizedInverseDepth;
  final int width;
  final int height;
  final DepthColormap colormap;
  final BoxFit fit;

  @override
  State<DepthMapImage> createState() => _DepthMapImageState();
}

class _DepthMapImageState extends State<DepthMapImage> {
  ui.Image? _image;
  int _generation = 0;

  @override
  void initState() {
    super.initState();
    _rebuildImage();
  }

  @override
  void didUpdateWidget(DepthMapImage oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!identical(oldWidget.normalizedInverseDepth,
            widget.normalizedInverseDepth) ||
        oldWidget.colormap != widget.colormap ||
        oldWidget.width != widget.width ||
        oldWidget.height != widget.height) {
      _rebuildImage();
    }
  }

  @override
  void dispose() {
    _generation++;
    _image?.dispose();
    super.dispose();
  }

  Future<void> _rebuildImage() async {
    final int generation = ++_generation;
    final ui.Image image = await _depthToImage(
      widget.normalizedInverseDepth,
      widget.width,
      widget.height,
      widget.colormap,
    );
    if (!mounted || generation != _generation) {
      image.dispose();
      return;
    }
    setState(() {
      _image?.dispose();
      _image = image;
    });
  }

  @override
  Widget build(BuildContext context) {
    final ui.Image? image = _image;
    if (image == null) {
      return const Center(child: CircularProgressIndicator());
    }
    return RawImage(
      image: image,
      fit: widget.fit,
      filterQuality: FilterQuality.medium,
    );
  }
}

Future<ui.Image> _depthToImage(
  Float32List depth,
  int width,
  int height,
  DepthColormap colormap,
) {
  final List<int> lut = colormapLut(colormap);
  final Uint8List rgba = Uint8List(width * height * 4);
  final int count = width * height;
  for (int i = 0; i < count; i++) {
    final double v = i < depth.length ? depth[i] : 0.0;
    final double clamped = v.isNaN ? 0.0 : v.clamp(0.0, 1.0);
    final int argb = lut[(clamped * 255.0).round()];
    final int dst = i * 4;
    rgba[dst] = (argb >> 16) & 0xFF;
    rgba[dst + 1] = (argb >> 8) & 0xFF;
    rgba[dst + 2] = argb & 0xFF;
    rgba[dst + 3] = 0xFF;
  }
  final Completer<ui.Image> completer = Completer<ui.Image>();
  ui.decodeImageFromPixels(
    rgba,
    width,
    height,
    ui.PixelFormat.rgba8888,
    completer.complete,
  );
  return completer.future;
}

/// Side-by-side comparison with a draggable split divider: original
/// photo on one side, colormapped depth on the other, hazard ROI
/// overlay on top (optional).
///
/// [split] is the divider position as a fraction of the width:
/// 0.0 = depth only, 1.0 = original only, 0.5 = half and half.
class DepthSplitView extends StatelessWidget {
  const DepthSplitView({
    super.key,
    required this.originalImageBytes,
    required this.normalizedInverseDepth,
    required this.depthWidth,
    required this.depthHeight,
    required this.colormap,
    required this.split,
    required this.onSplitChanged,
    this.hazard,
    this.showHazard = false,
  });

  /// Encoded original photo (JPEG/PNG bytes), or null before picking.
  final Uint8List? originalImageBytes;
  final Float32List? normalizedInverseDepth;
  final int depthWidth;
  final int depthHeight;
  final DepthColormap colormap;
  final double split;
  final ValueChanged<double> onSplitChanged;
  final HazardAssessment? hazard;
  final bool showHazard;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return AspectRatio(
      aspectRatio: 1.0,
      child: ClipRRect(
        borderRadius: BorderRadius.circular(16),
        child: LayoutBuilder(
          builder: (BuildContext context, BoxConstraints constraints) {
            final double width = constraints.maxWidth;
            final double height = constraints.maxHeight;
            return GestureDetector(
              behavior: HitTestBehavior.opaque,
              onHorizontalDragUpdate: (DragUpdateDetails details) {
                if (width > 0) {
                  onSplitChanged(
                    (details.localPosition.dx / width).clamp(0.0, 1.0),
                  );
                }
              },
              onTapDown: (TapDownDetails details) {
                if (width > 0) {
                  onSplitChanged(
                    (details.localPosition.dx / width).clamp(0.0, 1.0),
                  );
                }
              },
              child: Stack(
                fit: StackFit.expand,
                children: <Widget>[
                  _buildDepthLayer(theme),
                  if (originalImageBytes != null)
                    ClipRect(
                      clipper: _LeftClipper(split),
                      child: Image.memory(
                        originalImageBytes!,
                        fit: BoxFit.cover,
                        gaplessPlayback: true,
                      ),
                    ),
                  if (showHazard && hazard != null)
                    CustomPaint(
                      painter: HazardOverlayPainter(assessment: hazard!),
                      size: Size(width, height),
                    ),
                  if (originalImageBytes != null &&
                      normalizedInverseDepth != null)
                    Positioned(
                      left: split * width - 1,
                      top: 0,
                      bottom: 0,
                      width: 2,
                      child: const ColoredBox(color: Colors.white),
                    ),
                  Positioned(
                    left: 8,
                    top: 8,
                    child: _labelChip('Original', theme),
                  ),
                  Positioned(
                    right: 8,
                    top: 8,
                    child: _labelChip('Relative depth', theme),
                  ),
                ],
              ),
            );
          },
        ),
      ),
    );
  }

  Widget _buildDepthLayer(ThemeData theme) {
    final Float32List? depth = normalizedInverseDepth;
    if (depth == null || depthWidth <= 0 || depthHeight <= 0) {
      return ColoredBox(
        color: theme.colorScheme.surfaceContainerHighest,
        child: Center(
          child: Padding(
            padding: const EdgeInsets.all(24),
            child: Text(
              originalImageBytes == null
                  ? 'Pick a photo, take one with the camera, or load the '
                      'synthetic sample to begin.'
                  : 'Press "Run depth" to estimate relative depth.',
              textAlign: TextAlign.center,
              style: theme.textTheme.bodyMedium,
            ),
          ),
        ),
      );
    }
    return DepthMapImage(
      normalizedInverseDepth: depth,
      width: depthWidth,
      height: depthHeight,
      colormap: colormap,
    );
  }

  Widget _labelChip(String text, ThemeData theme) {
    return DecoratedBox(
      decoration: BoxDecoration(
        color: Colors.black54,
        borderRadius: BorderRadius.circular(8),
      ),
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
        child: Text(
          text,
          style: theme.textTheme.labelSmall?.copyWith(color: Colors.white),
        ),
      ),
    );
  }
}

class _LeftClipper extends CustomClipper<Rect> {
  const _LeftClipper(this.fraction);

  final double fraction;

  @override
  Rect getClip(Size size) {
    return Rect.fromLTWH(0, 0, size.width * fraction.clamp(0.0, 1.0),
        size.height);
  }

  @override
  bool shouldReclip(_LeftClipper oldClipper) =>
      oldClipper.fraction != fraction;
}

/// Draws the hazard region of interest and a status banner.
///
/// The ROI is the lower-center box analyzed by `assessHazard`; its
/// border color follows the assessed level. This is a relative
/// near-field heuristic only — it never displays a distance in meters.
class HazardOverlayPainter extends CustomPainter {
  const HazardOverlayPainter({required this.assessment});

  final HazardAssessment assessment;

  @override
  void paint(Canvas canvas, Size size) {
    final Color color = switch (assessment.level) {
      HazardLevel.none => Colors.greenAccent,
      HazardLevel.watch => Colors.amberAccent,
      HazardLevel.near => Colors.redAccent,
    };
    final Rect roi = Rect.fromLTRB(
      assessment.roiLeft * size.width,
      assessment.roiTop * size.height,
      assessment.roiRight * size.width,
      assessment.roiBottom * size.height,
    );
    final Paint fill = Paint()
      ..color = color.withValues(alpha: 0.12)
      ..style = PaintingStyle.fill;
    final Paint border = Paint()
      ..color = color
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.5;
    canvas.drawRect(roi, fill);
    canvas.drawRect(roi, border);

    final String label =
        'Near-field ROI: ${(assessment.nearFraction * 100).toStringAsFixed(0)}% '
        'of frame-nearest pixels (relative)';
    final TextPainter textPainter = TextPainter(
      text: TextSpan(
        text: label,
        style: const TextStyle(
          color: Colors.white,
          fontSize: 11,
          fontWeight: FontWeight.w600,
        ),
      ),
      textDirection: TextDirection.ltr,
      maxLines: 2,
    )..layout(maxWidth: size.width - 16);
    final Rect banner = Rect.fromLTWH(
      8,
      size.height - textPainter.height - 16,
      textPainter.width + 16,
      textPainter.height + 8,
    );
    final Paint bannerPaint = Paint()..color = Colors.black54;
    canvas.drawRRect(
      RRect.fromRectAndRadius(banner, const Radius.circular(8)),
      bannerPaint,
    );
    textPainter.paint(canvas, Offset(banner.left + 8, banner.top + 4));
  }

  @override
  bool shouldRepaint(HazardOverlayPainter oldDelegate) {
    return oldDelegate.assessment.level != assessment.level ||
        oldDelegate.assessment.nearFraction != assessment.nearFraction ||
        oldDelegate.assessment.roiLeft != assessment.roiLeft ||
        oldDelegate.assessment.roiTop != assessment.roiTop ||
        oldDelegate.assessment.roiRight != assessment.roiRight ||
        oldDelegate.assessment.roiBottom != assessment.roiBottom;
  }
}
