"""Which shelf? Compare zero-shot shelf-choice rules on labeled samples where
the person is engaged (touch or look) with a named shelf. Labels used ONLY
for scoring; every rule and its order was fixed before scoring.

  nearest     : shelf nearest the foot point
  wrist>near  : shelf containing a wrist, else nearest
  M1 ray      : shelf hit by the M1 facing ray (1 x body height), else nearest
  WHENet ray  : shelf hit by the WHENet yaw ray, else nearest
  combined M1 : wrist shelf, else M1 ray shelf, else nearest
  combined WH : wrist shelf, else WHENet ray shelf, else nearest
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_shelf_samples import shelf_polys  # noqa: E402
from eval_interior_direction import (REACH, cast, head_centre, m1_direction,  # noqa: E402
                                     whenet_direction, whenet_yaws)
from eval_shelf_zero_shot import load_js, wrist_shelf  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--heads", required=True)
    ap.add_argument("--zones", required=True)
    ap.add_argument("--whenet", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pool, shelves = load_js(a.pool), shelf_polys(a.zones)
    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    idx = {(int(r[1]), int(r[0])): i for i, r in enumerate(rows)}

    sets = {}
    for spec in a.labels:
        name, path = spec.split("=", 1)
        sets[name] = [r for r in csv.DictReader(
            l for l in open(path, newline="", encoding="utf-8") if not l.startswith("#"))
            if not r["skip"] and r["interaction"] in ("touch_or_take", "looking_only")
            and r["shelf"] not in ("", "none")]
    yaws = whenet_yaws(a.whenet, a.heads, {r["sample_id"] for v in sets.values() for r in v})
    rules = ["nearest", "wrist>near", "M1 ray", "WHENet ray", "combined M1", "combined WH"]
    rep = {}
    for name, labs in sets.items():
        hit = {k: 0 for k in rules}
        for r in labs:
            s = pool[r["sample_id"]]
            i = idx[(int(r["track_id"]), int(r["frame"]))]
            row, kp = rows[i], kpts[i]
            h, o = row[5] - row[3], head_centre(rows[i], kpts[i])
            near, ws = s["nearest_shelf"], wrist_shelf(s, shelves)
            m1 = cast(o, m1_direction(kp), REACH * h, shelves)
            wh = cast(o, whenet_direction(yaws[r["sample_id"]]), REACH * h, shelves)
            pred = {"nearest": near, "wrist>near": ws or near, "M1 ray": m1 or near,
                    "WHENet ray": wh or near, "combined M1": ws or m1 or near,
                    "combined WH": ws or wh or near}
            for k in rules:
                hit[k] += int(pred[k] == r["shelf"])
        rep[name] = {"n": len(labs), **{k: hit[k] / len(labs) for k in rules}}
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(f"{'rule':12s} " + "  ".join(f"{n}(n={v['n']})" for n, v in rep.items()))
    for k in rules:
        print(f"{k:12s} " + "  ".join(f"{v[k]*100:5.0f}%       " for v in rep.values()))


if __name__ == "__main__":
    main()
