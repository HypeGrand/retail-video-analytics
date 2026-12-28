"""One labeling panel per track (person) for staff vs customer (Task 3).

Panel = 4 body crops taken at evenly spaced detections of the track (the
largest box in each quarter) + a full-frame thumbnail with the person boxed.
Tracks that ever stand inside E_STORE come first. Labels from this tool are
used ONLY to score zero-shot staff detectors.
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--zones", required=True)
    ap.add_argument("--tool", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    d = np.load(a.tracks)
    rows = d["rows"]
    store = [np.array(p, np.float32) for p in json.loads(Path(a.zones).read_text())["entrance"]["E_STORE"]]
    inside = np.array([any(cv2.pointPolygonTest(p, (float((r[2] + r[4]) / 2), float(r[5])), False) >= 0
                           for p in store) for r in rows])

    picks, meta = {}, []
    for t in np.unique(rows[:, 1].astype(int)):
        m = rows[:, 1] == t
        rr, ii = rows[m], inside[m]
        chunks = np.array_split(np.arange(len(rr)), min(4, len(rr)))
        sel = [int(c[np.argmax(rr[c, 5] - rr[c, 3])]) for c in chunks if len(c)]
        for k in sel:
            picks.setdefault(int(rr[k, 0]), []).append((int(t), rr[k, 2:6].copy()))
        meta.append({"track_id": int(t), "n_det": int(m.sum()), "n_in_store": int(ii.sum()),
                     "t_start": round(float(rr[0, 0]) / 30, 1), "t_end": round(float(rr[-1, 0]) / 30, 1),
                     "frames": [int(rr[k, 0]) for k in sel]})

    out = Path(a.out)
    (out / "panels").mkdir(parents=True, exist_ok=True)
    crops, thumbs = {}, {}
    cap = cv2.VideoCapture(a.video)
    fi = -1
    for f in sorted(picks):
        while fi < f:
            ok, img = cap.read()
            fi += 1
        for t, b in picks[f]:
            x1, y1, x2, y2 = b.astype(int)
            pad = int(0.1 * (y2 - y1))
            c = img[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
            crops.setdefault(t, []).append(cv2.resize(c, (max(1, int(260 * c.shape[1] / max(c.shape[0], 1))), 260)))
            if t not in thumbs:
                th = img.copy()
                cv2.rectangle(th, (x1, y1), (x2, y2), (0, 230, 255), 3)
                thumbs[t] = cv2.resize(th, (462, 260))
    for m in meta:
        t = m["track_id"]
        tiles = [c[:, :200] if c.shape[1] > 200 else np.pad(c, ((0, 0), (0, 200 - c.shape[1]), (0, 0)))
                 for c in crops[t]]
        cv2.imwrite(str(out / "panels" / f"T{t:04d}.jpg"), np.hstack(tiles + [thumbs[t]]),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        m["sample_id"] = f"T{t:04d}"
    meta.sort(key=lambda m: (-(m["n_in_store"] > 0), m["t_start"]))
    (out / "samples.js").write_text("window.SAMPLES = " + json.dumps(meta) + ";")
    shutil.copy2(a.tool, out / "label_tool.html")
    print(f"{len(meta)} tracks -> {out}")


if __name__ == "__main__":
    main()
