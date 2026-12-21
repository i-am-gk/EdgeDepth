"""Add grayscale INT8-depth and error assets for canvas colourising.

The web explorer colourises grayscale normalised maps in the browser, so
INT8 depth and |FP32-INT8| error need grayscale assets in addition to the
pre-colourised Inferno ones from make_figures_assets.py. Reads the cached
normalised predictions in models/pred_cache.npz (produced by benchmark.py);
no new inference, no new numbers. Error grayscale uses a fixed scale:
value = clip(|FP32-INT8| / 0.25, 0, 1), so scenes are comparable.
Run after make_figures_assets.py.
"""
from __future__ import annotations
import json
import numpy as np
from common import ASSETS, MODELS, frame_paths, svg_wrap_image, write_json

ERROR_VMAX = 0.25


def gray_svg(map01: np.ndarray) -> str:
    g = np.repeat((np.clip(map01, 0, 1) * 255).astype(np.uint8)[..., None], 3, 2)
    return svg_wrap_image(g, quality=80, max_w=512)


def main() -> None:
    manifest = json.loads((ASSETS / "manifest.json").read_text())
    paths = frame_paths()
    z = np.load(MODELS / "pred_cache.npz")
    for scene in manifest["scenes"]:
        idx = next(i for i, p in enumerate(paths) if p.stem == scene["id"])
        fp32 = z[f"onnx_fp32_392_{idx}"]
        int8 = z[f"onnx_int8_dynamic_392_{idx}"]
        err = np.abs(fp32 - int8)
        for kind, m in [("depth_int8_gray", int8),
                        ("error_fp32_int8_gray", err / ERROR_VMAX)]:
            name = f"{scene['id']}_{kind}.svg"
            (ASSETS / name).write_text(gray_svg(m))
            scene["assets"][kind] = name
        scene["error_gray_vmax"] = ERROR_VMAX
    manifest["total_asset_bytes"] = sum(p.stat().st_size for p in ASSETS.glob("*.svg"))
    manifest["asset_count"] = len(list(ASSETS.glob("*.svg")))
    write_json(ASSETS / "manifest.json", manifest)
    print("assets:", manifest["asset_count"], "bytes:", manifest["total_asset_bytes"])


if __name__ == "__main__":
    main()
