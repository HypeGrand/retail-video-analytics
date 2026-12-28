"""Draw staff vs customer (CLIP zero-shot, per tracked person) on the video.

Per-person CLIP score comes from eval_staff_zero_shot.py output
(per_track[track_id]["clip"] = mean P(staff) over up to 8 crops).
STAFF if score > 0.5 (fixed boundary). Tracks with no score are drawn grey.
Uses saved tracks.npz; detections every `stride` frames are held between.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

STAFF, CUST, NA = (0, 140, 255), (230, 160, 40), (160, 160, 160)


def put(img, text, org, color, scale=0.45):
    cv2.putText(img, text, org, 0, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, 0, scale, color, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--scores", required=True, help="staff_zero_shot json")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Staff detection: CLIP zero-shot, P(staff) > 0.5")
    a = ap.parse_args()

    d = np.load(a.tracks)
    rows = d["rows"]
    per = json.loads(Path(a.scores).read_text())["per_track"]
    def tag(v):
        if "head" in v or "body" in v:
            h, b = v.get("head"), v.get("body")
            return "h" + ("-" if h is None else f"{h:.2f}") + " b" + ("-" if b is None else f"{b:.2f}")
        s = v.get("score", v.get("clip"))
        return None if s is None else f"{s:.2f}"
    score = {int(t): tag(v) for t, v in per.items()}
    is_staff = {int(t): (v["pred"] == "staff") if "pred" in v else v.get("clip", 0) > 0.5 for t, v in per.items()}
    n_staff_ids = sum(is_staff.values())
    by_frame = {}
    for i, r in enumerate(rows):
        by_frame.setdefault(int(r[0]), []).append(i)

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(3)), int(cap.get(4))
    out = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    held, f = [], 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if f % a.stride == 0:
            held = by_frame.get(f, [])
        ns = nc = 0
        for i in held:
            t = int(rows[i][1])
            x1, y1, x2, y2 = rows[i][2:6].astype(int)
            s = score.get(t)
            if t not in is_staff:
                col, txt = NA, f"#{t} n/a"
            elif is_staff[t]:
                col, txt, ns = STAFF, f"#{t} STAFF {s or ''}", ns + 1
            elif s is None:
                col, txt = NA, f"#{t} undetermined"
            else:
                col, txt, nc = CUST, f"#{t} customer {s}", nc + 1
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 3 if col == STAFF else 1)
            put(img, txt, (x1, max(14, y1 - 6)), col)
        cv2.rectangle(img, (0, 0), (640, 54), (0, 0, 0), -1)
        put(img, f"{a.title}  ({n_staff_ids} IDs flagged)",
            (8, 20), (255, 255, 255), 0.45)
        put(img, f"t={f / fps:6.1f}s   staff on screen: {ns}   customers: {nc}", (8, 44), STAFF, 0.5)
        out.write(img)
        f += 1
    out.release()
    print(f"wrote {f} frames -> {a.out}")


if __name__ == "__main__":
    main()
