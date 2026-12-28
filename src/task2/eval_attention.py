"""Evaluate Task 2 attention rules against the manual shelf labels.

Labels (300 samples, 272 usable) are used ONLY to score a few rules that were
written down before scoring; nothing is fitted to them.

Each labelled sample (old yolo11s track + frame) is matched to the yolo11m
detection in the same frame with box IoU >= 0.5. Ground truth:
  engaged  = interaction in {looking_only, touch_or_take} with a named shelf;
  shelf    = the labelled shelf letter (A-L).
Rules (per detection, no nearest-shelf fallback = "not attending" allowed):
  R1 wrist > head     : wrist in a shelf, else WHENet head ray   (current)
  R2 head only        : WHENet head ray
  R3 wrist > head > body : R1, else body-orientation ray (M1 shoulder normal)
  R4 wrist > body     : wrist, else body-orientation ray
  R5 wrist only
Reported: engaged precision / recall, and shelf accuracy on engaged samples
(also restricted to shelves A-D).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling"))
from build_shelf_samples import shelf_polys  # noqa: E402
from eval_interior_direction import REACH, cast, head_centre, m1_direction  # noqa: E402


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / max(u, 1e-6)


def main():
    ap = argparse.ArgumentParser()
    for k in ("features", "labels", "old_tracks", "new_tracks", "zones", "out"):
        ap.add_argument("--" + k.replace("_", "-"), dest=k, required=True, nargs="+" if k == "labels" else None)
    a = ap.parse_args()
    F = json.loads(Path(a.features).read_text())
    fps = F["fps"]
    shelves = shelf_polys(a.zones)
    old = np.load(a.old_tracks)["rows"]
    oldk = {(int(r[1]), int(r[0])): r for r in old}
    nd = np.load(a.new_tracks)
    nrows, nkp = nd["rows"], nd["kpts"]
    nidx = {}
    for i, r in enumerate(nrows):
        nidx.setdefault(int(r[0]), []).append(i)
    feat = {}
    for tid, seq in F["tracks"].items():
        for row in seq:
            feat[(int(tid), int(round(row[0] * fps)))] = row
    labs = []
    for p in a.labels:
        labs += [r for r in csv.DictReader(open(p, encoding="utf-8")) if not r["skip"] and r["interaction"]
                 and r["interaction"] != "cannot_tell"]
    rules = ["R1 wrist>head", "R2 head", "R3 wrist>head>body", "R4 wrist>body", "R5 wrist"]
    res = {k: {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "shelf_ok": 0, "shelf_n": 0, "abcd_ok": 0, "abcd_n": 0} for k in rules}
    n_match = 0
    for r in labs:
        fr = int(r["frame"])
        o = oldk.get((int(r["track_id"]), fr))
        if o is None:
            continue
        cand = [(iou(o[2:6], nrows[i, 2:6]), i) for i in nidx.get(fr, [])]
        if not cand or max(cand)[0] < 0.5:
            continue
        i = max(cand)[1]
        row = feat.get((int(nrows[i, 1]), fr))
        if row is None:  # skipped as mirror reflection
            continue
        n_match += 1
        wrist, head = row[2] or None, row[3] or None
        body = cast(head_centre(nrows[i], nkp[i]), m1_direction(nkp[i]), REACH * (nrows[i, 5] - nrows[i, 3]), shelves)
        pred = {"R1 wrist>head": wrist or head, "R2 head": head, "R3 wrist>head>body": wrist or head or body,
                "R4 wrist>body": wrist or body, "R5 wrist": wrist}
        gt_eng = r["interaction"] in ("looking_only", "touch_or_take") and r["shelf"] not in ("", "none")
        for k in rules:
            p = pred[k]
            m = res[k]
            if gt_eng and p:
                m["tp"] += 1
            elif gt_eng:
                m["fn"] += 1
            elif p:
                m["fp"] += 1
            else:
                m["tn"] += 1
            if gt_eng:
                m["shelf_n"] += 1
                m["shelf_ok"] += int(p == r["shelf"])
                if r["shelf"] in "ABCD":
                    m["abcd_n"] += 1
                    m["abcd_ok"] += int(p == r["shelf"])
    out = {"matched_samples": n_match}
    print(f"matched labelled samples: {n_match}")
    print(f"{'rule':20s} prec  rec   shelf-acc(all) shelf-acc(A-D)")
    for k in rules:
        m = res[k]
        pr = m["tp"] / max(m["tp"] + m["fp"], 1)
        rc = m["tp"] / max(m["tp"] + m["fn"], 1)
        out[k] = {**m, "precision": round(pr, 3), "recall": round(rc, 3),
                  "shelf_acc": round(m["shelf_ok"] / max(m["shelf_n"], 1), 3),
                  "shelf_acc_ABCD": round(m["abcd_ok"] / max(m["abcd_n"], 1), 3)}
        print(f"{k:20s} {pr:.2f}  {rc:.2f}  {out[k]['shelf_acc']:.2f} (n={m['shelf_n']})     "
              f"{out[k]['shelf_acc_ABCD']:.2f} (n={m['abcd_n']})")
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
