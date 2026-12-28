"""Export head and upper-body crops of every detection of the staff tracks,
to pick which ones go into the staff database.

Output folder:
  crops/H_<track>_<frame>.jpg   head crop (same cut as staff_db.py)
  crops/B_<track>_<frame>.jpg   upper-body crop (shoulders to hips)
  candidates.js                 window.CANDS = [{track_id, frame, box, head, body}]
  db_picker.html                copied from src/staff/db_picker.html
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling"))
from eval_staff_head_body import head_box  # noqa: E402
from staff_db import upper_body_box  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ("gallery", "tracks", "video", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    tr = set(json.loads(Path(a.gallery).read_text())["tracks"])
    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    idx = [i for i in range(len(rows)) if int(rows[i, 1]) in tr]
    by_f = {}
    for i in idx:
        by_f.setdefault(int(rows[i, 0]), []).append(i)
    cap = cv2.VideoCapture(a.video)
    W, H = int(cap.get(3)), int(cap.get(4))
    fi, img, cands = -1, None, []
    for f in sorted(by_f):
        while fi < f:
            ok, img = cap.read()
            fi += 1
        for i in by_f[f]:
            t = int(rows[i, 1])
            rec = {"track_id": t, "frame": f, "box": [float(x) for x in rows[i, 2:6]], "head": None, "body": None}
            for part, b, size in (("head", head_box(rows[i, 2:6], kpts[i], W, H), (200, 200)),
                                  ("body", upper_body_box(kpts[i], W, H), None)):
                if b is None:
                    continue
                c = img[b[1]:b[3], b[0]:b[2]]
                if size is None:
                    size = (max(1, int(240 * c.shape[1] / c.shape[0])), 240)
                name = f"{part[0].upper()}_{t:04d}_{f:05d}.jpg"
                cv2.imwrite(str(out / "crops" / name), cv2.resize(c, size))
                rec[part] = name
            cands.append(rec)
    (out / "candidates.js").write_text("window.CANDS = " + json.dumps(cands) + ";")
    shutil.copy(Path(__file__).with_name("db_picker.html"), out / "db_picker.html")
    print(len(cands), "detections |", sum(c["head"] is not None for c in cands), "head |",
          sum(c["body"] is not None for c in cands), "body")


if __name__ == "__main__":
    main()
