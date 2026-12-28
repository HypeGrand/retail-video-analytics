"""Zero-shot comparison of YOLO11-pose sizes (n/s/m/l) for head / body
orientation, scored against manual labels (labels are used ONLY for
scoring: no training, no threshold tuning).

For every labeled sample, the frame is re-run through each pose model; the
detection with the highest IoU to the labeled person box supplies the
keypoints, and the fixed keypoint rules from compare_orientation.py
(rule_head / rule_body, KP_VIS=0.3 set before any label existed) give the
prediction. A labeled person the model does not detect (IoU < 0.3) counts
as "not toward" (the pipeline would have no keypoints either) and is
reported as a miss.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from compare_orientation import metrics, rule_body, rule_head  # noqa: E402

MATCH_IOU = 0.3


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--samples", required=True, help="samples.csv with boxes")
    ap.add_argument("--video", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    boxes = {r["sample_id"]: [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
             for r in csv.DictReader(open(a.samples, newline=""))}
    labels = [r for r in csv.DictReader(
        l for l in open(a.labels, newline="", encoding="utf-8") if not l.startswith("#"))
        if not r.get("skip")]
    yh = np.array([r["head_label"] == "toward_store" for r in labels], int)
    yb = np.array([r["body_label"] == "toward_store" for r in labels], int)
    by_frame = {}
    for k, r in enumerate(labels):
        by_frame.setdefault(int(r["frame"]), []).append(k)

    models = {Path(m).stem: YOLO(m) for m in a.models}
    pred = {n: {"head": np.zeros(len(labels), int), "body": np.zeros(len(labels), int),
                "miss": np.zeros(len(labels), int), "sec": 0.0} for n in models}

    cap = cv2.VideoCapture(a.video)
    fi, frame = -1, None
    for f in sorted(by_frame):
        while fi < f:
            ok, frame = cap.read()
            fi += 1
        for n, m in models.items():
            t0 = time.perf_counter()
            res = m.predict(frame, imgsz=a.imgsz, conf=0.25, classes=[0], verbose=False)[0]
            pred[n]["sec"] += time.perf_counter() - t0
            det = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
            kp = res.keypoints.data.cpu().numpy() if res.keypoints is not None else None
            for k in by_frame[f]:
                b = boxes[labels[k]["sample_id"]]
                ious = [iou(b, d) for d in det]
                if not ious or max(ious) < MATCH_IOU:
                    pred[n]["miss"][k] = 1
                    continue
                j = int(np.argmax(ious))
                pred[n]["head"][k] = rule_head(kp[j])
                pred[n]["body"][k] = rule_body(kp[j])

    report = {"n_samples": len(labels), "n_frames": len(by_frame), "imgsz": a.imgsz,
              "match_iou": MATCH_IOU, "models": {}}
    for n, p in pred.items():
        report["models"][n] = {
            "head": metrics(yh, p["head"]), "body": metrics(yb, p["body"]),
            "miss_rate": float(p["miss"].mean()),
            "sec_per_frame": p["sec"] / len(by_frame)}
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(f"samples={len(labels)} frames={len(by_frame)}")
    print(f"{'model':16s} head_bal head_f1 body_bal body_f1 miss  s/frame")
    for n, r in report["models"].items():
        print(f"{n:16s} {r['head']['balanced_acc']:.2f}     {r['head']['f1']:.2f}    "
              f"{r['body']['balanced_acc']:.2f}     {r['body']['f1']:.2f}    "
              f"{r['miss_rate']:.2f}  {r['sec_per_frame']:.2f}")


if __name__ == "__main__":
    main()
