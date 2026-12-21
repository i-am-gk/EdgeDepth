# EdgeDepth — Mobile Benchmark Guide (Snapdragon 695)

Exact steps for Ghani to run the Flutter companion on his Snapdragon 695
(6 GB RAM) phone and produce `results/snapdragon_695.json`.

> **Status until you do this:** the mobile column is
> **"Pending on-device run"**. The Flutter app was hand-written as a
> scaffold and has not been compiled or tested on a device yet. No
> mobile latency/FPS number exists until this guide is completed and
> the exported JSON is committed. Do not copy desktop numbers into the
> mobile column.

> **What the model outputs:** affine-invariant **relative inverse
> depth** (brighter = nearer within the frame). It is not metric depth;
> never report meters from this app. The hazard overlay is a relative
> near-field heuristic only.

---

## 1. Install Flutter

1. Install Flutter (stable channel) for your OS from
   <https://docs.flutter.dev/get-started/install>.
2. Install Android Studio (for the Android SDK + platform tools), or at
   minimum the Android command-line tools.
3. Verify:

   ```bash
   flutter --version
   flutter doctor
   ```

   Fix anything `flutter doctor` flags under "Android toolchain"
   (accept licenses with `flutter doctor --android-licenses`).
   The app needs Dart ≥ 3.7 (required by `flutter_onnxruntime` 1.10.0);
   any current stable Flutter satisfies this.

## 2. Get the exported ONNX models

You need the three exports of Depth-Anything-V2-Small:

- `depth_anything_v2_small_fp32.onnx`
- `depth_anything_v2_small_fp16.onnx`
- `depth_anything_v2_small_int8.onnx` (INT8 dynamic quantization)

Either:

- **Run the export pipeline** in `ml_pipeline/` (see its README for the
  exact command), or
- **Download them from the project's GitHub Release** if one has been
  published with the model files attached.

Check the file names match exactly — the app loads these asset paths
and will show a clear error naming the missing file otherwise.

## 3. Place the models in the app

```bash
cp depth_anything_v2_small_fp32.onnx mobile_flutter/assets/models/
cp depth_anything_v2_small_fp16.onnx mobile_flutter/assets/models/
cp depth_anything_v2_small_int8.onnx mobile_flutter/assets/models/
```

Model files are gitignored; do not commit them. If you replace a model
later, rebuild/re-run the app — new assets are not picked up by hot
reload.

## 4. Fetch dependencies

```bash
cd mobile_flutter
flutter pub get
```

If this fails on plugin/Gradle versions, or the first build fails on
missing launcher icons, regenerate the platform folders for your
Flutter version and re-apply the documented changes
(`minSdk 24`, CAMERA permission, `proguard-rules.pro`) — see
`mobile_flutter/README.md`, "Android config notes". Back up `lib/`,
`pubspec.yaml` and `assets/` first (or rely on `git diff`).

## 5. Connect the Snapdragon 695 phone

1. On the phone: **Settings → About phone → tap "Build number" 7 times**
   to enable Developer options.
2. **Settings → Developer options → enable "USB debugging"**.
3. Connect the phone by USB, unlock it, and accept the
   "Allow USB debugging?" prompt (tick "Always allow from this
   computer" if you like).
4. Verify the computer sees it:

   ```bash
   flutter devices
   ```

   Your phone should be listed. If not, try another cable/port and
   re-check the USB mode is file transfer, not charge-only.

## 6. Build and run in release mode

```bash
flutter run --release
```

**Release mode is mandatory for benchmarking.** Debug mode is far
slower and its numbers must never be reported.

First, sanity-check the app before benchmarking:

1. Load the **Sample** image, press **Run depth** with FP32 — you
   should see a colormapped depth map and an inference time. (The
   sample is synthetic shapes; this only checks the pipeline.)
2. Pick a real photo from the **Gallery**, run depth, drag the split
   slider, switch colormaps, toggle the hazard overlay. Near objects
   should be brighter than far ones. If the map looks inverted
   (far = bright), stop and check the export's output convention
   before benchmarking — note it in the results.
3. Repeat the quick run for FP16 and INT8 to confirm all three model
   files load. If FP16 fails with a tensor-type error, the export
   likely declares a float16 input: flip
   `fp16ModelExpectsFloat16Input` in
   `mobile_flutter/lib/services/depth_engine.dart` and re-run.

## 7. Prepare the phone for honest numbers

Thermal throttling is the biggest source of fake "slow" (or
inconsistent) mobile numbers. Before each benchmark session:

- Battery **above 50%**, phone **not charging** if possible (charging
  adds heat). If you must stay plugged in for `flutter run`, note it
  in the Notes field.
- Let the phone **cool down** — don't benchmark right after gaming,
  camera use, or a previous benchmark burst. Wait a few minutes
  between variant runs.
- **Close other apps**, especially anything using CPU/GPU/network in
  the background.
- Keep the screen on during the run (the app does this naturally while
  you watch it), brightness at a normal level.
- Same conditions for every variant: same threads setting, same
  warmup/timed counts.

## 8. Run the benchmark

Open the **Benchmark** screen (speed icon / "Open benchmark screen").

Protocol — identical in spirit to the desktop pipeline:

| Setting | Value |
|---|---|
| Input | Fixed synthetic 392×392 (built into the app) |
| Warmup runs | **≥ 5** (default 10) |
| Timed runs | **≥ 30** (default 50) |
| Timing | Inference only (ONNX Runtime session execution; decode/pre/post excluded) |
| Execution provider | CPU (recorded in JSON) |
| Threads | Pick one (default 4) and keep it for all variants |

Steps per variant (FP32, then FP16, then INT8):

1. Select the variant and thread count.
2. Fill in the device fields accurately:
   - **Device model:** your exact handset name.
   - **SoC:** `Snapdragon 695`
   - **RAM (GB):** `6`
   - **Android version:** from Settings → About phone (e.g. `14`).
   - **Notes:** e.g. `repeat 1/3, phone cool, not charging`.
3. Tap **Run benchmark** and wait for it to finish. Don't touch the
   phone during timed runs.
4. **Repeat the whole run 3 times** (letting the phone cool briefly
   between repeats). Report the **median** of the three runs' mean
   latencies, or keep all three JSON records — never cherry-pick the
   fastest single run.
5. Tap **Copy JSON** after the run you are reporting.

## 9. Save the result into the repo

Paste the copied JSON into:

```
results/snapdragon_695.json
```

One JSON record = one variant + one thread setting. Options:

- Keep one file per variant, e.g. `results/snapdragon_695_fp32.json`,
  `results/snapdragon_695_fp16.json`, `results/snapdragon_695_int8.json`, or
- Combine records into a single JSON list in `snapdragon_695.json`:
  `[ { ...fp32 record... }, { ...fp16 record... }, { ...int8 record... } ]`.

Either is fine as long as each record keeps the schema below intact.
Commit the JSON (not the model files) and update the README/results
tables from these numbers only.

## 10. What the JSON fields mean

Example shape (values are placeholders, **not** measurements):

```json
{
  "schema_version": 1,
  "benchmark": "edgedepth-mobile",
  "date_iso8601": "2026-12-21T20:00:00.000",
  "device": "<exact handset model>",
  "soc": "Snapdragon 695",
  "ram_gb": 6.0,
  "android_version": "<e.g. 14>",
  "model": {
    "name": "Depth-Anything-V2-Small",
    "variant": "FP32 | FP16 | INT8",
    "file": "depth_anything_v2_small_fp32.onnx",
    "depth_type": "affine-invariant relative inverse depth (not metric)"
  },
  "input_size": [392, 392],
  "threads": 4,
  "execution_provider": "CPU",
  "warmup_runs": 10,
  "timed_runs": 50,
  "latency_ms": {
    "mean": 0.0, "std": 0.0, "p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0
  },
  "fps_mean": 0.0,
  "raw_latencies_ms": [0.0],
  "notes": "repeat 1/3, phone cool, not charging"
}
```

| Field | Meaning |
|---|---|
| `date_iso8601` | When the run finished (phone local time). |
| `device` / `soc` / `ram_gb` / `android_version` | Hardware/software identity of the test phone, as entered. Be exact — this is what makes the number reproducible. |
| `model.variant` | FP32, FP16, or INT8 (dynamic quantization). |
| `input_size` | Model input resolution, always `[392, 392]` here. |
| `threads` | ONNX Runtime intra-op CPU threads. Compare variants only at equal threads. |
| `execution_provider` | What actually ran (`CPU`). Never claim GPU/NPU unless that provider was selected and verified. |
| `warmup_runs` / `timed_runs` | Protocol counts. Warmup runs are discarded; stats come from timed runs only. |
| `latency_ms.mean/std` | Mean and population standard deviation of timed inference latencies. High std relative to mean usually means thermal throttling or background load — re-run cooler. |
| `latency_ms.p50/p95` | Median and 95th-percentile latency. p95 shows worst-case-ish behaviour better than max. |
| `latency_ms.min/max` | Fastest/slowest single timed run. Don't headline min. |
| `fps_mean` | `1000 / mean latency`. **Inference-only FPS**, not end-to-end camera FPS (decode, preprocessing, rendering excluded). Label it that way wherever reported. |
| `raw_latencies_ms` | Every timed run, in order. Kept so anyone can recompute stats or spot throttling drift (latencies creeping up over the run). |
| `notes` | Conditions: repeat number, charging state, thermal notes. |

## 11. Honesty checklist before publishing numbers

- [ ] Release build (`flutter run --release`), not debug.
- [ ] ≥5 warmup, ≥30 timed runs, 392×392, same threads per variant.
- [ ] Phone cool, battery >50%, background apps closed.
- [ ] 3 repeats done; median (or all three) reported, not the best.
- [ ] Device/SoC/RAM/Android fields filled in exactly.
- [ ] FPS labelled inference-only; depth labelled relative, not metric.
- [ ] JSON committed to `results/`; README tables updated from JSON only.
- [ ] Any failure (e.g. a variant that would not load/run) reported
      as a failure with the error, not silently dropped.
