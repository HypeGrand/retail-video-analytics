"""Extract individual body crops (6 per track, evenly spread in time) for the
staff reference picker. Output: crops/<id>.jpg + crops.js metadata + tool.
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

N = 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--tool", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = np.load(a.tracks)["rows"]
    want, meta = {}, []
    for t in np.unique(rows[:, 1].astype(int)):
        ii = np.where(rows[:, 1] == t)[0]
        for i in ii[np.linspace(0, len(ii) - 1, min(N, len(ii))).astype(int)]:
            want.setdefault(int(rows[i, 0]), []).append(int(i))
    out = Path(a.out)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    fi, img = -1, None
    for f in sorted(want):
        while fi < f:
            ok, img = cap.read()
            fi += 1
        for i in want[f]:
            t = int(rows[i, 1])
            x1, y1, x2, y2 = rows[i, 2:6].astype(int)
            c = img[max(0, y1):y2, max(0, x1):x2]
            if c.size == 0:
                continue
            cid = f"T{t:04d}_F{f:05d}"
            cv2.imwrite(str(out / "crops" / f"{cid}.jpg"),
                        cv2.resize(c, (max(1, int(200 * c.shape[1] / c.shape[0])), 200)))
            meta.append({"id": cid, "track_id": t, "frame": f, "box": [int(x1), int(y1), int(x2), int(y2)]})
    meta.sort(key=lambda m: (m["track_id"], m["frame"]))
    (out / "crops.js").write_text("window.CROPS = " + json.dumps(meta) + ";")
    shutil.copy2(a.tool, out / "ref_picker.html")
    print(len(meta), "crops ->", out)


if __name__ == "__main__":
    main()
