"""Make a shelf-interaction labeling subset for interior.mp4.

Keeps deduplicated samples (from build_samples.py) where the person is near
a shelf polygon, or a wrist keypoint falls inside one. NEAR_PX is only a
sampling filter so the labeler does not page through people far from any
shelf; it is NOT an analytic threshold (that is decided later from labels).

Each panel = zoomed crop around the person with all shelf polygons drawn
and lettered (yellow = person box, cyan dots = wrists) + full-frame thumbnail
for global context.
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

KP_VIS = 0.3
LWR, RWR = 9, 10


def shelf_polys(zones_path):
    z = json.loads(Path(zones_path).read_text())["interior"]
    out = {}
    for name, polys in z.items():
        if name.startswith("I_SHELF_"):
            out[name[-1].upper()] = [np.array(p, np.float32) for p in polys]
    return dict(sorted(out.items()))


def draw_shelves(img, shelves):
    over = img.copy()
    for letter, polys in shelves.items():
        for p in polys:
            cv2.fillPoly(over, [p.astype(np.int32)], (60, 160, 60))
    img = cv2.addWeighted(over, 0.25, img, 0.75, 0)
    for letter, polys in shelves.items():
        for p in polys:
            cv2.polylines(img, [p.astype(np.int32)], True, (40, 200, 40), 1)
            cx, cy = p.mean(0).astype(int)
            cv2.putText(img, letter, (cx - 6, cy + 6), 0, 0.7, (0, 0, 0), 3)
            cv2.putText(img, letter, (cx - 6, cy + 6), 0, 0.7, (255, 255, 255), 1)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True, help="samples_tau* folder")
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--zones", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--tool", required=True)
    ap.add_argument("--near-px", type=float, default=80.0)
    a = ap.parse_args()

    src = Path(a.samples)
    js = (src / "samples.js").read_text()
    recs = json.loads(js[js.index("["):js.rindex("]") + 1])
    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    idx = {(int(r[1]), int(r[0])): i for i, r in enumerate(rows)}
    shelves = shelf_polys(a.zones)

    keep = []
    for r in recs:
        i = idx.get((r["track_id"], r["frame"]))
        if i is None:
            continue
        foot = (float((r["x1"] + r["x2"]) / 2), float(r["y2"]))
        best = max((cv2.pointPolygonTest(p, foot, True), k)
                   for k, ps in shelves.items() for p in ps)
        wrist_in = []
        for j in (LWR, RWR):
            x, y, c = kpts[i][j]
            if c > KP_VIS:
                for k, ps in shelves.items():
                    if any(cv2.pointPolygonTest(p, (float(x), float(y)), False) >= 0 for p in ps):
                        wrist_in.append(k)
        if best[0] >= -a.near_px or wrist_in:
            r = dict(r, foot_dist_px=round(float(best[0]), 1), nearest_shelf=best[1],
                     wrists=[[round(float(kpts[i][j][0]), 1), round(float(kpts[i][j][1]), 1)]
                             if kpts[i][j][2] > KP_VIS else None for j in (LWR, RWR)])
            keep.append(r)

    dst = src.parent / f"{src.name}_shelves"
    (dst / "panels").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    by_frame = {}
    for r in keep:
        by_frame.setdefault(r["frame"], []).append(r)
    fi, frame = -1, None
    for f in sorted(by_frame):
        while fi < f:
            ok, frame = cap.read()
            fi += 1
            if not ok:
                break
        base = draw_shelves(frame, shelves)
        H, W = base.shape[:2]
        for r in by_frame[f]:
            img = base.copy()
            x1, y1, x2, y2 = (int(r[k]) for k in ("x1", "y1", "x2", "y2"))
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 230, 255), 2)
            for w in r["wrists"]:
                if w:
                    cv2.circle(img, (int(w[0]), int(w[1])), 4, (255, 255, 0), -1)
            bw, bh = x2 - x1, y2 - y1
            half = max(bw * 1.6, bh * 0.9, 180)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            X1, Y1 = int(max(0, cx - half)), int(max(0, cy - half))
            X2, Y2 = int(min(W, cx + half)), int(min(H, cy + half))
            crop = cv2.resize(img[Y1:Y2, X1:X2], None,
                              fx=420 / (Y2 - Y1), fy=420 / (Y2 - Y1))
            thumb = cv2.resize(img, (int(W * 420 / H), 420))
            cv2.imwrite(str(dst / "panels" / f"{r['sample_id']}.jpg"),
                        np.hstack([crop, thumb]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    (dst / "samples.js").write_text("window.SAMPLES = " + json.dumps(keep) + ";")
    shutil.copy2(a.tool, dst / "label_tool.html")
    print(f"{len(keep)} of {len(recs)} samples near shelves "
          f"({len({r['track_id'] for r in keep})} tracks) -> {dst}")


if __name__ == "__main__":
    main()
