"""Fetch properly licensed frames + a walking/street video from Wikimedia Commons.

Uses Commons API (list=search then prop=imageinfo/videoinfo; the
generator=search endpoint intermittently returns cirrussearch-too-busy).
Accepts only CC0 / Public domain / CC BY / CC BY-SA. Records exact file
page URL, licence and author in DATA_SOURCES.md + data_manifest.json.
Images are downloaded as ~800px-wide thumbnails into data/frames/
(gitignored). Video frames are extracted with OpenCV into
data/video_frames/ (gitignored); the source video is not committed.

Run:  python data/fetch_data.py
"""
from __future__ import annotations
import json, re, sys, time, urllib.parse, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml_pipeline"))
from common import strip_html  # noqa: E402

API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "EdgeDepth/1.0 (open research project; github.com/i-am-gk/EdgeDepth)"}
ALLOWED = ("cc0", "public domain", "cc by", "cc by-sa")  # prefix match, lower

# (slug, search query) — diverse indoor/outdoor, depth-rich scenes
QUERIES = [
    ("living_room", "living room interior sofa"),
    ("kitchen", "kitchen interior"),
    ("office", "office interior desks"),
    ("bedroom", "bedroom interior bed"),
    ("piccadilly_street", "staircase steps building interior photograph"),
    ("corridor", "corridor hallway interior"),
    ("library", "library interior bookshelves"),
    ("street_pedestrians", "pedestrians street crossing"),
    ("city_street", "city street buildings traffic"),
    ("park_path", "park path trees people"),
    ("market", "street market stalls people"),
    ("train_station", "train station platform interior"),
    ("cafe_interior", "cafe interior tables"),
    ("garden", "garden path flowers"),
    ("bridge", "bridge river city"),
    ("classroom", "classroom interior desks"),
]
VIDEO_QUERIES = [
    "walking street people", "pedestrians walking city",
    "walking through market", "street walking point of view",
    "people walking sidewalk", "walking in the park people",
    "shopping street people walking", "train station people walking",
    "city sidewalk pedestrians video",
]

def api(params: dict) -> dict:
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)

def download(url: str, dest: Path) -> int:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f:
        n = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk); n += len(chunk)
    return n

def search_titles(query: str, limit: int = 40) -> list[str]:
    # Commons search intermittently returns cirrussearch-too-busy; retry.
    for attempt in range(6):
        d = api({"action": "query", "format": "json", "formatversion": 2,
                 "list": "search", "srsearch": query, "srnamespace": 6,
                 "srlimit": limit})
        if "error" not in d:
            return [s["title"] for s in d.get("query", {}).get("search", [])]
        print(f"[retry] search busy ({query!r}) attempt {attempt+1}")
        time.sleep(4 + attempt * 3)
    return []

REJECT_TITLE = ("painting", "drawing", "illustration", "google art",
                "walters", "met dp", "diagram", "map of", "poster",
                "engraving", "lithograph", "sketch")

def imageinfo(titles: list[str]) -> list[dict]:
    out = []
    for i in range(0, len(titles), 20):
        d = api({"action": "query", "format": "json", "formatversion": 2,
                 "titles": "|".join(titles[i:i + 20]), "prop": "imageinfo",
                 "iiprop": "url|extmetadata|size|mime", "iiurlwidth": 800})
        out += d.get("query", {}).get("pages", [])
    return out

def licence_ok(em: dict) -> tuple[bool, str]:
    lic = (em.get("LicenseShortName", {}).get("value") or "").strip()
    low = lic.lower()
    # reject NC / ND variants explicitly
    if "-nc" in low or "-nd" in low or "noncommercial" in low:
        return False, lic
    return any(low.startswith(a) for a in ALLOWED), lic

def fetch_images(target: int = 14) -> list[dict]:
    frames = ROOT / "data" / "frames"; frames.mkdir(parents=True, exist_ok=True)
    used_titles, records = set(), []
    for slug, query in QUERIES:
        if len(records) >= target:
            break
        try:
            pages = imageinfo(search_titles(query))
        except Exception as e:
            print(f"[warn] search failed {slug}: {e}"); continue
        for p in pages:
            title = p.get("title", "")
            if title in used_titles or not p.get("imageinfo") or any(k in title.lower() for k in REJECT_TITLE):
                continue
            ii = p["imageinfo"][0]; em = ii.get("extmetadata", {})
            ok, lic = licence_ok(em)
            w, h = ii.get("width", 0), ii.get("height", 0)
            if not ok or ii.get("mime") != "image/jpeg":
                continue
            if w < 900 or h < 550 or not (0.75 <= w / max(h, 1) <= 2.4):
                continue
            dest = frames / f"{len(records):02d}_{slug}.jpg"
            try:
                n = download(ii["thumburl"], dest)
            except Exception as e:
                print(f"[warn] download failed {title}: {e}"); continue
            if n < 15000:  # suspiciously small / likely placeholder
                dest.unlink(missing_ok=True); continue
            used_titles.add(title)
            rec = {
                "file": dest.name, "slug": slug, "query": query,
                "commons_title": title,
                "file_page_url": ii.get("descriptionurl", ""),
                "downloaded_thumb_url": ii.get("thumburl", ""),
                "licence": lic,
                "licence_url": em.get("LicenseUrl", {}).get("value", ""),
                "author": strip_html(em.get("Artist", {}).get("value", ""))[:200],
                "credit": strip_html(em.get("Credit", {}).get("value", ""))[:200],
                "original_width": w, "original_height": h, "bytes": n,
            }
            records.append(rec)
            print(f"[ok] {dest.name} <- {title} [{lic}] {n}B")
            break
    return records

def fetch_video(max_frames: int = 96) -> dict:
    """Find a CC walking/street video, download a modest derivative, extract frames."""
    result = {"status": "not_found", "attempts": []}
    for query in VIDEO_QUERIES:
        try:
            titles = [t for t in search_titles(query, 30)
                      if t.lower().endswith((".webm", ".ogv", ".mp4"))]
            pages = imageinfo(titles[:20]) if titles else []
        except Exception as e:
            result["attempts"].append({"query": query, "error": str(e)}); continue
        for p in pages:
            if not p.get("imageinfo"):
                continue
            ii = p["imageinfo"][0]; em = ii.get("extmetadata", {})
            ok, lic = licence_ok(em)
            if not ok or not str(ii.get("mime", "")).startswith("video/"):
                continue
            # Originals can be GBs; use a transcoded derivative and
            # estimate its size from bandwidth x duration.
            url, est_bytes, duration = ii["url"], ii.get("size", 0), None
            try:
                d = api({"action": "query", "format": "json", "formatversion": 2,
                         "titles": p["title"], "prop": "videoinfo",
                         "viprop": "derivatives|url|size|mime"})
                for pg in d.get("query", {}).get("pages", []):
                    for vi in pg.get("videoinfo", []):
                        duration = vi.get("duration")
                        derivs = [x for x in vi.get("derivatives", [])
                                  if 320 <= x.get("width", 0) <= 854
                                  and "webm" in str(x.get("type", ""))]
                        if derivs and duration:
                            best = sorted(derivs, key=lambda x: x["width"])[-1]
                            url = best["src"]
                            est_bytes = int(best.get("bandwidth", 0) * duration / 8)
            except Exception as e:
                result["attempts"].append({"title": p["title"], "derivative_error": str(e)})
            if not duration or not (15 <= duration <= 300) or est_bytes > 45 * 1024 * 1024:
                result["attempts"].append(
                    {"title": p["title"],
                     "skip": f"duration={duration} est_derivative_bytes={est_bytes}"})
                continue
            dest = ROOT / "data" / "source_video.webm"
            try:
                n = download(url, dest)
            except Exception as e:
                result["attempts"].append({"title": p["title"], "download_error": str(e)})
                continue
            frames = extract_frames(dest, max_frames)
            if frames["count"] < 40:
                result["attempts"].append({"title": p["title"],
                                           "skip": f"only {frames['count']} frames"})
                dest.unlink(missing_ok=True); continue
            result.update({
                "status": "ok", "query": query, "commons_title": p["title"],
                "file_page_url": ii.get("descriptionurl", ""),
                "downloaded_url": url, "licence": lic,
                "licence_url": em.get("LicenseUrl", {}).get("value", ""),
                "author": strip_html(em.get("Artist", {}).get("value", ""))[:200],
                "video_bytes": n, **frames})
            print(f"[ok] video {p['title']} [{lic}] frames={frames['count']}")
            return result
    return result

def extract_frames(video: Path, max_frames: int) -> dict:
    import cv2  # opencv-python-headless
    out = ROOT / "data" / "video_frames"; out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.jpg"):
        old.unlink()
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    # sample evenly across at most the middle 80% to skip titles/fades
    start = int(total * 0.1) if total > 0 else 0
    usable = max(total - 2 * start, 1) if total > 0 else max_frames
    step = max(1, usable // max_frames)
    count, idx = 0, 0
    while count < max_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start + idx * step)
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if w > 800:
            frame = cv2.resize(frame, (800, round(h * 800 / w)))
        cv2.imwrite(str(out / f"v{count:03d}.jpg"), frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        count += 1; idx += 1
    cap.release()
    return {"count": count, "source_total_frames": total, "source_fps": fps,
            "sample_step_frames": step, "sample_start_frame": start}

def write_sources(images, video):
    manifest = {"images": images, "video": video}
    (ROOT / "data" / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    lines = ["# Data sources", "",
             "All frames fetched by `data/fetch_data.py` from Wikimedia Commons",
             "(CC0 / Public domain / CC BY / CC BY-SA only; NC/ND rejected).",
             "Downloaded media is gitignored; this file + `data_manifest.json`",
             "record provenance so the fetch is reproducible.", "",
             "## Still frames (`data/frames/`, ~800px-wide thumbnails)", ""]
    for r in images:
        lines += [f"### {r['file']}",
                  f"- Commons file: {r['commons_title']}",
                  f"- File page: {r['file_page_url']}",
                  f"- Licence: {r['licence']} ({r['licence_url']})",
                  f"- Author: {r['author'] or 'see file page'}",
                  f"- Original size: {r['original_width']}x{r['original_height']}", ""]
    lines += ["## Video (temporal sequence, `data/video_frames/`)", ""]
    if video.get("status") == "ok":
        lines += [f"- Commons file: {video['commons_title']}",
                  f"- File page: {video['file_page_url']}",
                  f"- Licence: {video['licence']} ({video['licence_url']})",
                  f"- Author: {video['author'] or 'see file page'}",
                  f"- Extracted frames: {video['count']} "
                  f"(step {video['sample_step_frames']} of "
                  f"{video['source_total_frames']} source frames @ "
                  f"{video['source_fps']} fps)", ""]
    else:
        lines += ["- No suitable CC-licensed walking/street video could be",
                  "  fetched in this run; see attempts in `data_manifest.json`.",
                  "  Temporal results, if any, are labelled with their actual",
                  "  frame source in `results/temporal_ablation.json`.", ""]
    (ROOT / "data" / "DATA_SOURCES.md").write_text("\n".join(lines))
    print(f"images={len(images)} video={video.get('status')}")

def main():
    images = fetch_images()
    video = fetch_video()
    write_sources(images, video)

if __name__ == "__main__":
    main()
