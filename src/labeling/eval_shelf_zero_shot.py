"""Score zero-shot shelf-interaction signals against manual labels.
Labels are used ONLY for scoring (no training, no threshold tuning).

Signals (all from YOLO11s-pose keypoints + the hand-drawn shelf polygons):
  touch   : a wrist keypoint (conf > 0.3) lies inside a shelf polygon
  shelf   : shelf containing a wrist if any, else the shelf nearest to the
            foot point (bottom-centre of the person box)
  engaged : touch, OR foot point within 0.6 x box height of a shelf
            (0.6 is the value fixed earlier to pick near-shelf samples,
            not chosen from labels)

Label mapping: engaged = touch_or_take or looking_only; not_engaged = not
engaged; cannot_tell / staff / bad_detection are excluded.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_shelf_samples import shelf_polys  # noqa: E402
from compare_orientation import metrics  # noqa: E402

NEAR_REL = 0.6


def load_js(p):
    js = Path(p).read_text()
    return {r["sample_id"]: r for r in json.loads(js[js.index("["):js.rindex("]") + 1])}


def wrist_shelf(r, shelves):
    for w in r.get("wrists") or []:
        if not w:
            continue
        for k, ps in shelves.items():
            if any(cv2.pointPolygonTest(p, (float(w[0]), float(w[1])), False) >= 0 for p in ps):
                return k
    return None


def score(label_csv, pool, shelves):
    rows = [r for r in csv.DictReader(
        l for l in open(label_csv, newline="", encoding="utf-8") if not l.startswith("#"))
        if not r["skip"] and r["interaction"] in ("touch_or_take", "looking_only", "not_engaged")]
    y_touch, p_touch, y_eng, p_eng, shelf_hits, shelf_n = [], [], [], [], 0, 0
    confusion = {}
    for r in rows:
        s = pool[r["sample_id"]]
        ws = wrist_shelf(s, shelves)
        h = s["y2"] - s["y1"]
        near = s["foot_dist_px"] >= -NEAR_REL * h
        pred_shelf = ws or s["nearest_shelf"]
        y_touch.append(int(r["interaction"] == "touch_or_take"))
        p_touch.append(int(ws is not None))
        y_eng.append(int(r["interaction"] != "not_engaged"))
        p_eng.append(int(ws is not None or near))
        if r["interaction"] != "not_engaged" and r["shelf"] not in ("", "none"):
            shelf_n += 1
            shelf_hits += int(pred_shelf == r["shelf"])
            key = f"{r['shelf']}->{pred_shelf}"
            confusion[key] = confusion.get(key, 0) + 1
    return {
        "n": len(rows),
        "touch": metrics(np.array(y_touch), np.array(p_touch)),
        "engaged": metrics(np.array(y_eng), np.array(p_eng)),
        "shelf_accuracy": shelf_hits / shelf_n if shelf_n else None,
        "shelf_n": shelf_n,
        "shelf_confusion": dict(sorted(confusion.items(), key=lambda kv: -kv[1])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--pool", required=True, help="samples.js with wrists/foot_dist")
    ap.add_argument("--zones", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pool, shelves = load_js(a.pool), shelf_polys(a.zones)
    rep = {"rules": {"touch": "wrist (conf>0.3) inside shelf polygon",
                     "shelf": "wrist shelf, else nearest shelf to foot point",
                     "engaged": f"touch or foot within {NEAR_REL} x box height of a shelf"},
           "sets": {}}
    for spec in a.labels:
        name, path = spec.split("=", 1)
        rep["sets"][name] = score(path, pool, shelves)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    for name, r in rep["sets"].items():
        t, e = r["touch"], r["engaged"]
        print(f"\n[{name}] n={r['n']}")
        print(f"  touch   acc {t['accuracy']:.2f} bal {t['balanced_acc']:.2f} prec {t['precision']:.2f} "
              f"rec {t['recall']:.2f} f1 {t['f1']:.2f}  (tp {t['tp']} fp {t['fp']} fn {t['fn']} tn {t['tn']})")
        print(f"  engaged acc {e['accuracy']:.2f} bal {e['balanced_acc']:.2f} prec {e['precision']:.2f} "
              f"rec {e['recall']:.2f} f1 {e['f1']:.2f}  (tp {e['tp']} fp {e['fp']} fn {e['fn']} tn {e['tn']})")
        print(f"  shelf   acc {r['shelf_accuracy']:.2f} on {r['shelf_n']} engaged samples; "
              f"top errors {[k for k in r['shelf_confusion'] if k.split('->')[0] != k.split('->')[1]][:5]}")


if __name__ == "__main__":
    main()
