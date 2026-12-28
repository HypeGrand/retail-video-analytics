"""End-to-end pipeline: raw videos -> annotated videos + CSVs for Tasks 1-3.

    python run_pipeline.py            # uses cached tracks if present
    python run_pipeline.py --retrack  # re-runs YOLO11m-pose + ByteTrack (slow on CPU)

Steps
  1. tracking      YOLO11m-pose + ByteTrack on both videos (every 3rd frame)
  2. staff         DINOv2 retrieval against the fixed staff gallery (entrance)
  3. Task 3        staff-customer pair features -> interaction sessions -> CSV
  4. Task 1        interest / entered / passed by -> CSV
  5. entrance video  Task 1 + Task 3 overlay + FINAL RESULTS card
  6. Task 2        shelf attention features (wrist / WHENet head ray) ->
                   interest events per shelf -> CSV + interior video
All parameters live in configs/; every value has its reason written there.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
W = ROOT / "work" / "pipeline"


def run(*args):
    print("\n>>", " ".join(str(a) for a in args[1:]), flush=True)
    subprocess.run([PY, *map(str, args[1:])] if args[0] == "py" else list(map(str, args)), check=True, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrack", action="store_true", help="re-run detection + tracking")
    ap.add_argument("--videos", default="raw_videos")
    a = ap.parse_args()
    V = ROOT / a.videos
    out_csv, out_vid = ROOT / "outputs" / "csv", ROOT / "outputs" / "videos"
    out_csv.mkdir(parents=True, exist_ok=True)
    out_vid.mkdir(parents=True, exist_ok=True)
    W.mkdir(parents=True, exist_ok=True)

    # 1. tracking
    tracks = {}
    for v in ("entrance", "interior"):
        tdir = ROOT / "work" / "tracks_m" / v
        if a.retrack or not (tdir / "tracks.npz").exists():
            run("py", "src/labeling/extract_tracks.py", "--video", V / f"{v}.mp4", "--out", tdir,
                "--model", "models/yolo11m-pose.pt")
        tracks[v] = tdir / "tracks.npz"

    # 2. staff recognition (entrance)
    staff = W / "staff_entrance.json"
    run("py", "src/staff/recognize.py", "--tracks", tracks["entrance"], "--video", V / "entrance.mp4",
        "--gallery", "models/staff_gallery/dinov2_staff_gallery.npz", "--thresholds", "configs/staff_thresholds.json",
        "--zones", "configs/zones.json", "--weights", "models/dinov2-small", "--out", staff)

    # 3. Task 3
    (W / "thumbs").mkdir(exist_ok=True)
    run("py", "src/task3/export_interaction_features.py", "--tracks", tracks["entrance"], "--staff", staff,
        "--thumbs", W / "thumbs", "--video", V / "entrance.mp4", "--out", W / "task3")
    run("py", "src/task3/write_csv.py", "--features", W / "task3" / "features.js",
        "--rules", "configs/task3_interaction_rules.json", "--out-dir", out_csv)

    # 4. Task 1
    run("py", "src/task1/classify_interest.py", "--tracks", tracks["entrance"], "--staff", staff,
        "--zones", "configs/zones.json", "--rules", "configs/task1_interest_rules.json", "--out-dir", out_csv)

    # 5. entrance video (Task 1 + Task 3)
    raw = W / "_entrance.mp4"
    run("py", "src/viz/render_entrance.py", "--video", V / "entrance.mp4", "--tracks", tracks["entrance"],
        "--staff", staff, "--zones", "configs/zones.json", "--t1-rules", "configs/task1_interest_rules.json",
        "--t3-features", W / "task3" / "features.js", "--t3-rules", "configs/task3_interaction_rules.json", "--out", raw)
    run("ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
        out_vid / "entrance_annotated.mp4")

    # 6. Task 2 (interior)
    feats = W / "task2_features.json"
    run("py", "src/task2/export_shelf_features.py", "--tracks", tracks["interior"], "--video", V / "interior.mp4",
        "--zones", "configs/zones.json", "--whenet", "models/whenet_1x3x224x224_prepost.onnx", "--out", feats)
    run("py", "src/task2/count_events.py", "--features", feats, "--rules", "configs/task2_interest_rules.json",
        "--zones", "configs/zones.json", "--out-dir", out_csv)
    raw = W / "_interior.mp4"
    run("py", "src/viz/render_interior.py", "--video", V / "interior.mp4", "--tracks", tracks["interior"],
        "--features", feats, "--rules", "configs/task2_interest_rules.json", "--zones", "configs/zones.json", "--out", raw)
    run("ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
        out_vid / "interior_annotated.mp4")
    for f in W.glob("_*.mp4"):
        f.unlink()
    print("\nDone. Outputs in outputs/csv and outputs/videos.")


if __name__ == "__main__":
    main()
