# EdgeDepth — Flutter mobile companion

On-device monocular **relative** depth inference and latency benchmarking
for EdgeDepth (Depth-Anything-V2-Small exported to ONNX: FP32 / FP16 /
INT8 dynamic quantization). Target device: Snapdragon 695, 6 GB RAM,
Android.

> **Honest status:** this app was hand-written as a scaffold and has
> **not been compiled or run** — there is no Flutter SDK in the
> environment where it was authored, and no APK has been tested. The
> first build on a real machine may surface small issues (plugin API
> drift, Gradle/plugin versions). Fix-forward notes are included below
> and as `TODO(edge)` comments in the code. Do not claim on-device
> numbers until the benchmark has actually been run on the phone
> (see `../MOBILE_BENCHMARK.md`).

> **Depth honesty:** Depth-Anything-V2-Small outputs affine-invariant
> **relative inverse depth**. Brighter = nearer *within that frame*.
> There is no metric scale, so the app never shows distances in meters.
> The hazard overlay is a relative near-field heuristic (lower-center
> ROI vs frame depth percentiles), not an obstacle detector.

## Structure

```
mobile_flutter/
  pubspec.yaml                  # deps: flutter_onnxruntime, image_picker
  analysis_options.yaml         # strict analyzer + lint rules (no flutter_lints)
  assets/models/                # put exported .onnx files here (gitignored)
  lib/
    main.dart                   # Material 3 app shell
    screens/
      home_screen.dart          # pick/capture/sample, run depth, controls
      benchmark_screen.dart     # warmup + timed runs, stats, JSON/CSV export
    services/
      depth_engine.dart         # DepthEngine abstraction + ONNX Runtime impl,
                                # preprocessing (392x392, ImageNet mean/std),
                                # postprocessing (percentile-clip normalize)
    widgets/
      depth_view.dart           # split-compare view, colormap rendering,
                                # hazard ROI overlay painter
    utils/
      model_variant.dart        # FP32/FP16/INT8 slots + asset paths
      colormaps.dart            # Inferno / Viridis / Grayscale LUTs
      ema.dart                  # EMA temporal smoothing
      hazard.dart               # relative near-field heuristic
      benchmark_logger.dart     # latency stats + JSON/CSV export schema
  android/                      # minimal hand-written Android config
  test/utils_test.dart          # pure-Dart unit tests for utils
```

## Dependencies (verified 2026-12-21 via pub.dev API)

| Package | Constraint | Note |
|---|---|---|
| `flutter_onnxruntime` | `^1.10.0` | Latest on pub.dev at authoring time. **There is no package named `onnxruntime_flutter`** on pub.dev (API returns `NoSuchKey`); this is the maintained plugin. Its README/API docs were used for the session/tensor calls in `depth_engine.dart`. |
| `image_picker` | `^1.1.2` | Latest was 1.2.4 but needs a very new Flutter; the wider constraint lets pub pick the newest release compatible with your SDK. Gallery + single camera capture. |

No `camera` plugin: live preview is a documented TODO in
`home_screen.dart`. No `share_plus`: export is copy-to-clipboard
(JSON/CSV), which is enough to get results into the repo.

## Model placement

Models are **not committed to git**. Place the exported files at:

```
assets/models/depth_anything_v2_small_fp32.onnx
assets/models/depth_anything_v2_small_fp16.onnx
assets/models/depth_anything_v2_small_int8.onnx
```

Get them from the `ml_pipeline/` export script in the repo root or from
a GitHub Release. After adding/replacing a model file, re-run the app
(assets are bundled at build time; hot reload does not pick up new
assets reliably — do a full restart/rebuild).

The engine reads the model's actual input/output tensor names instead
of hard-coding them, so export-script naming differences should not
break it. One known unknown: if the FP16 export declares a float16
*input* tensor, flip `fp16ModelExpectsFloat16Input` in
`lib/services/depth_engine.dart` (the conversion code is already there).
INT8 dynamic quantization normally keeps FP32 inputs/outputs.

## How to run

Full step-by-step (including USB debugging and the benchmark protocol)
is in [`../MOBILE_BENCHMARK.md`](../MOBILE_BENCHMARK.md). Short version:

```bash
cd mobile_flutter
flutter pub get
flutter run --release   # with the Snapdragon 695 phone connected
```

Use `--release` for any timing: debug builds are much slower and the
numbers would be meaningless.

## Android config notes

- `minSdk = 24` (Android 7.0) in `android/app/build.gradle.kts`, with
  the reasoning in a comment there (ONNX Runtime arm64 libraries,
  image_picker/AndroidX assumptions, honest device class).
- `AndroidManifest.xml` declares the `CAMERA` permission (camera
  hardware not required — gallery/sample flows work without it).
- `android/app/proguard-rules.pro` contains the
  `-keep class ai.onnxruntime.** { *; }` rule the plugin requires for
  release builds.
- Release builds use debug signing so `flutter run --release` works
  immediately; add a real signing config before any distribution.
- This scaffold ships **no launcher icon resources** and Gradle/Kotlin
  plugin versions in `android/settings.gradle.kts` are placeholders
  from a recent template. If the first build complains, regenerate the
  platform folders for your installed Flutter SDK and re-apply the
  three changes above:

  ```bash
  cd mobile_flutter
  flutter create . --project-name edgedepth_mobile --org com.edgedepth
  # then re-check: minSdk 24, CAMERA permission, proguard-rules.pro,
  # and that lib/, pubspec.yaml and assets/ were not overwritten
  # (back them up first / use git diff).
  ```

## What the UI does

- **Model selector:** FP32 / FP16 / INT8.
- **Image source:** gallery, camera capture, or a synthetic sample
  (drawn shapes, labelled as such — pipeline check only).
- **Split slider:** drag on the image or use the slider to compare
  original vs colormapped relative depth.
- **Colormap switcher:** Inferno / Viridis / Grayscale
  (bright = near).
- **EMA smoothing slider:** retention 0–0.95 blending successive depth
  maps; reset on image/model change.
- **Hazard toggle:** lower-center ROI overlay + banner with the
  relative near-field fraction. Never meters.
- **CPU threads:** 1 / 2 / 4 (ONNX Runtime intra-op threads, CPU
  execution provider only — recorded in benchmark JSON).
- **Benchmark screen:** warmup + timed runs on a fixed synthetic
  392×392 input, mean/std/p50/p95/min/max/FPS (inference-only),
  copyable JSON matching `results/snapdragon_695.json` schema + CSV.

## Tests

```bash
flutter test   # pure-Dart utils tests; not yet run (no SDK at authoring)
```
