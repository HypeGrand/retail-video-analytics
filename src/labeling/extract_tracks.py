"""Stage 1 of the head/body orientation labeling workflow.

Runs a pretrained person-pose model with a multi-object tracker over a video and
stores, for every sampled frame and every tracked person:
  - person box, detector score, track ID
  - 17 COCO body keypoints (x, y, confidence)

Nothing here makes a behavioral judgement. It only records measurements (layer L0
of the Step 1 framework). Output: one Parquet/CSV-free compressed .npz plus a
JSON manifest, so later stages can be re-run without re-running the model.

Processing parameters (not behavioral thresholds):
  --stride   : run the model on every Nth frame. Default 3 (= 10 fps at 30 fps
               source). Chosen to keep CPU run time manageable on this laptop
               while staying dense enough for the tracker to follow walkers.
               Change it if you want denser sampling.
  --imgsz    : model input size. 1280 = native video width, so small walkway
               people are not shrunk further before detection.
  --conf     : minimum detector score to keep a box. Kept low (0.25, the
               library default) so that we do not silently drop far-away
               people; low-quality crops can be labeled "can't tell" instead.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--model", default="yolo11m-pose.pt")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--max-frames", type=int, default=0, help="debug: stop early")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    rows = []  # frame, track_id, x1, y1, x2, y2, score
    kpts = []  # 17 x 3
    frame_idx = -1
    t0 = time.time()
    processed = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        frame_idx += 1
        if frame_idx % args.stride:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        # persist=True keeps tracker state between calls; bytetrack is the
        # ultralytics default motion-based tracker (no appearance / face features).
        res = model.track(frame, persist=True, imgsz=args.imgsz, conf=args.conf,
                          classes=[0], tracker="bytetrack.yaml", verbose=False)[0]
        if res.boxes is not None and res.boxes.id is not None:
            b = res.boxes.xyxy.cpu().numpy()
            s = res.boxes.conf.cpu().numpy()
            ids = res.boxes.id.cpu().numpy().astype(int)
            k = res.keypoints.data.cpu().numpy()  # (n, 17, 3)
            for i in range(len(ids)):
                rows.append([frame_idx, ids[i], *b[i], s[i]])
                kpts.append(k[i])
        processed += 1
        if processed % 100 == 0:
            el = time.time() - t0
            print(f"frame {frame_idx}/{n_total}  {processed / el:.2f} it/s  "
                  f"rows={len(rows)}", flush=True)
        if args.max_frames and processed >= args.max_frames:
            break
    cap.release()

    np.savez_compressed(out / "tracks.npz",
                        rows=np.array(rows, dtype=np.float32).reshape(-1, 7),
                        kpts=np.array(kpts, dtype=np.float32).reshape(-1, 17, 3))
    (out / "manifest.json").write_text(json.dumps({
        "video": str(Path(args.video).resolve()), "fps": fps, "n_frames": n_total,
        "stride": args.stride, "imgsz": args.imgsz, "conf": args.conf,
        "model": args.model, "tracker": "bytetrack.yaml",
        "rows_columns": ["frame", "track_id", "x1", "y1", "x2", "y2", "score"],
        "seconds": round(time.time() - t0, 1),
    }, indent=2))
    print("done", len(rows), "detections")


if __name__ == "__main__":
    main()
