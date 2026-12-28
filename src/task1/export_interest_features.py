"""Task 1: per-person observation sequences for the interest-duration explorer.

For every tracked person who is NOT predicted staff (configs/staff_thresholds.json
+ the DINOv2 staff scores), one sample per processed frame (stride 3 = 0.1 s):
  t      seconds
  z      zone of the foot point: W = E_WALKWAY, S = E_STORE, O = other
  h      head toward store (M1 rule_head: nose + both eyes visible)
  b      body toward store (M1 rule_body: left shoulder on image right)
  v      foot-point speed, px/s (box-height normalised: body heights per second),
         from a centred 1 s window
Plus per person: entered = foot point crossed into E_STORE and stayed there
for >= the chosen entry hold time (computed in the explorer), first and
last time, and a thumbnail. Nothing is thresholded here: all durations and
rules are set by me in work/task1/interest_explorer.html.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling"))
from compare_orientation import rule_body, rule_head  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ("tracks", "zones", "staff", "thumbs", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "thumbs").mkdir(parents=True, exist_ok=True)

    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    z = json.loads(Path(a.zones).read_text())["entrance"]
    polys = {k: [np.array(p, np.float32) for p in z[n]] for k, n in (("W", "E_WALKWAY"), ("S", "E_STORE"))}
    staff = {int(t) for t, v in json.loads(Path(a.staff).read_text())["per_track"].items() if v["pred"] == "staff"}

    def zone(x, y):
        for k in ("S", "W"):
            if any(cv2.pointPolygonTest(p, (float(x), float(y)), False) >= 0 for p in polys[k]):
                return k
        return "O"

    people = []
    n_inside_only = 0
    for t in np.unique(rows[:, 1]).astype(int):
        if t in staff:
            continue
        ii = np.where(rows[:, 1] == t)[0]
        ii = ii[np.argsort(rows[ii, 0])]
        fx = (rows[ii, 2] + rows[ii, 4]) / 2
        fy = rows[ii, 5]
        bh = np.maximum(rows[ii, 5] - rows[ii, 3], 1)
        ts = rows[ii, 0] / a.fps
        seq = []
        for k, i in enumerate(ii):
            w = np.where(np.abs(ts - ts[k]) <= 0.5)[0]
            dt = ts[w[-1]] - ts[w[0]]
            v = 0.0 if dt <= 0 else float(np.hypot(fx[w[-1]] - fx[w[0]], fy[w[-1]] - fy[w[0]]) / dt / np.median(bh[w]))
            seq.append([round(float(ts[k]), 2), zone(fx[k], fy[k]), rule_head(kpts[i]), rule_body(kpts[i]), round(v, 3)])
        if not any(x[1] == "W" for x in seq):
            n_inside_only += 1  # Task 1 population = people seen outside the store
            continue
        src = Path(a.thumbs) / f"T{t:04d}.jpg"
        if src.exists():
            shutil.copy(src, out / "thumbs" / src.name)
        people.append({"track_id": int(t), "seq": seq})
    print(n_inside_only, "people never seen in the walkway dropped (inside the store only)")
    meta = {"fps": a.fps, "stride_s": 0.1, "n_people": len(people), "n_staff_excluded": len(staff), "people": people}
    (out / "features.js").write_text("window.T1 = " + json.dumps(meta, separators=(",", ":")) + ";")
    print(len(people), "customers |", len(staff), "staff excluded |", sum(len(p["seq"]) for p in people), "samples")


if __name__ == "__main__":
    main()
