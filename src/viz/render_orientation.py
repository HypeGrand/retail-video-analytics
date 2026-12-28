"""Draw head / body direction (zero-shot keypoint rule M1) on the video.

Uses the saved tracking output (tracks.npz from extract_tracks.py), so no
model is re-run. Detections exist every `stride` frames; in between, the
last detection of each track is held so the overlay does not flicker.

Per person: skeleton (COCO 17), track ID, and
  HEAD toward / away : nose + both eyes visible (rule_head)
  BODY toward / away : person's left shoulder on image right (rule_body)
Box colour: green = head toward store, grey = not.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling"))
from compare_orientation import KP_VIS, rule_body, rule_head  # noqa: E402

SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12),
            (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
            (0, 1), (0, 2), (1, 3), (2, 4)]
GREEN, GREY, RED = (60, 220, 60), (170, 170, 170), (40, 40, 230)


def put(img, text, org, color, scale=0.45):
    cv2.putText(img, text, org, 0, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, 0, scale, color, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--zones", default=None)
    ap.add_argument("--zone-video", default="entrance")
    ap.add_argument("--stride", type=int, default=3, help="tracking stride")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    by_frame = {}
    for i, r in enumerate(rows):
        by_frame.setdefault(int(r[0]), []).append(i)
    boundary = None
    if a.zones:
        z = json.loads(Path(a.zones).read_text())[a.zone_video]
        if "E_BOUNDARY" in z:
            b = z["E_BOUNDARY"]
            boundary = np.array(b["points"] if isinstance(b, dict) else b, np.int32).reshape(-1, 1, 2)

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(3)), int(cap.get(4))
    out = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    held, f = [], 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if f % a.stride == 0:  # processed frame: replace (may be empty)
            held = by_frame.get(f, [])
        if boundary is not None:
            cv2.polylines(img, [boundary], False, RED, 2)
        n_toward = 0
        for i in held:
            x1, y1, x2, y2 = rows[i][2:6].astype(int)
            kp = kpts[i]
            head, body = rule_head(kp), rule_body(kp)
            n_toward += head
            col = GREEN if head else GREY
            for p, q in SKELETON:
                if kp[p, 2] > KP_VIS and kp[q, 2] > KP_VIS:
                    cv2.line(img, tuple(kp[p, :2].astype(int)), tuple(kp[q, :2].astype(int)),
                             (255, 200, 0), 1, cv2.LINE_AA)
            for j in range(17):
                if kp[j, 2] > KP_VIS:
                    cv2.circle(img, tuple(kp[j, :2].astype(int)), 2, (0, 255, 255), -1)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2 if head else 1)
            put(img, f"#{int(rows[i][1])}", (x1, max(12, y1 - 18)), (255, 255, 255))
            put(img, f"H:{'TOWARD' if head else 'away'} B:{'TOWARD' if body else 'away'}",
                (x1, max(24, y1 - 5)), col)
        cv2.rectangle(img, (0, 0), (470, 54), (0, 0, 0), -1)
        put(img, "Zero-shot rule M1 (YOLO11s-pose keypoints)", (8, 20), (255, 255, 255), 0.5)
        put(img, f"frame {f}  t={f / fps:6.1f}s  heads toward store: {n_toward}",
            (8, 44), GREEN, 0.5)
        out.write(img)
        f += 1
    out.release()
    print(f"wrote {f} frames -> {a.out}")


if __name__ == "__main__":
    main()
