# EdgeDepth ML pipeline

Depth-Anything-V2-Small (`depth-anything/Depth-Anything-V2-Small-hf`)
exported and benchmarked for mobile deployment research.

**Semantics:** the model predicts affine-invariant *relative inverse
depth* (larger = nearer), not metric metres. Fidelity numbers are drift
vs the FP32 baseline on per-image normalised [0,1] maps, not accuracy
vs LiDAR ground truth. The hazard overlay is a relative near-field
heuristic (normalised-depth percentile in a lower-centre ROI).
Snapdragon 695 (6 GB): **Pending on-device run**.

## Reproduce (in order)

```bash
python3 -m venv ~/workspace/edgedepth-venv   # venv outside the repo
source ~/workspace/edgedepth-venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r ml_pipeline/requirements.txt

python data/fetch_data.py            # Commons CC frames + video -> data/ (gitignored media)
python ml_pipeline/export_models.py  # ONNX FP32/FP16/INT8 (+static/LiteRT attempts) -> models/ (gitignored)
python ml_pipeline/benchmark.py      # results/benchmarks.json + hardware_info.json
python ml_pipeline/temporal.py       # results/temporal_ablation.json
python ml_pipeline/make_figures_assets.py  # docs/figures/*.svg + results/assets/*.svg
python ml_pipeline/make_gray_assets.py     # grayscale INT8/error assets for web colourising
python ml_pipeline/make_readme.py          # README.md + CV_SUMMARY.md from results/*.json
```

Primary input 392×392 (28×14, fixed shape, dynamic batch); secondary
518×518 FP32. Preprocessing: squash-resize to the fixed square, /255,
ImageNet mean/std from the HF preprocessor config. This differs from
the HF default keep-aspect-ratio resizing, deliberately, for
fixed-shape mobile export.

Every number in `results/*.json` comes from executing these scripts on
the host recorded in `results/hardware_info.json`. Export
successes/failures with exact errors: `docs/export_notes.md`.
Data provenance/licences: `data/DATA_SOURCES.md`.
