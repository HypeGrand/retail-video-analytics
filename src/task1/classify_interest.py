"""Task 1: interested / entered / passed by, per non-staff person (entrance).

Rules (configs/task1_interest_rules.json, set by me):
  look      = M1_face (nose + both eyes visible) while the foot point is in
              E_WALKWAY and before the person enters the store;
  interested= a continuous look run >= interest_min_look_s (1.7 s), OR the
              person entered the store (entered_counts_as_interested,
              decision step 56: entering is the strongest attention signal the
              list includes - "approaching the entrance" - and the face is often
              hidden because people walk into the store away from the camera);
  looker    = looked (any face run) but every run < 1.7 s ;
  entered   = foot point in E_STORE for a continuous run >= entry_min_in_store_s;
  runs tolerate detector dropouts < dropout_tolerance_s within ONE track.
All of it is online and causal per track (decision delay = tolerance), so it
can run on a live stream. Population: people seen in the walkway.
Outputs a per-person table and the three Task 1 numbers.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling"))
from compare_orientation import rule_head  # noqa: E402


def runs(ts, flags, tol):
    """Continuous runs of True, bridging gaps <= tol. Returns [(t0, t1)]."""
    out = []
    for t, f in zip(ts, flags):
        if not f:
            continue
        if out and t - out[-1][1] <= tol + 1e-6:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [(a, b) for a, b in out]


def classify(rows, kpts, staff, zones, rules, fps=30.0, dt=0.1):
    store = [np.array(q, np.float32) for q in zones["E_STORE"]]
    walk = [np.array(q, np.float32) for q in zones["E_WALKWAY"]]
    inside = lambda polys, x, y: any(cv2.pointPolygonTest(q, (float(x), float(y)), False) >= 0 for q in polys)
    thr = rules["interest_min_look_s"]
    tol = rules["fixed_constants"]["dropout_tolerance_s"]
    ent = rules["fixed_constants"]["entry_min_in_store_s"]
    people = []
    for t in np.unique(rows[:, 1]).astype(int):
        if t in staff:
            continue
        ii = np.where(rows[:, 1] == t)[0]
        ii = ii[np.argsort(rows[ii, 0])]
        ts = rows[ii, 0] / fps
        fx, fy = (rows[ii, 2] + rows[ii, 4]) / 2, rows[ii, 5]
        inw = np.array([inside(walk, x, y) for x, y in zip(fx, fy)])
        if not inw.any():
            continue
        ins = np.array([inside(store, x, y) for x, y in zip(fx, fy)])
        entry = next(((a, b) for a, b in runs(ts, ins, tol) if b - a + dt >= ent - 1e-6), None)
        t_entry = entry[0] if entry else None
        face = np.array([bool(rule_head(kpts[i])) for i in ii])
        use = inw & (ts < t_entry if t_entry is not None else True)
        R = [(a, b + dt) for a, b in runs(ts[use], face[use], tol)]
        longest = max((b - a for a, b in R), default=0.0)
        look_hit = next((a + thr for a, b in R if b - a >= thr - 1e-6), None)  # moment the look rule fires
        # entry is confirmed once the person has been in E_STORE for entry_min_in_store_s (causal)
        entry_hit = (t_entry + ent) if (t_entry is not None and rules.get("entered_counts_as_interested")) else None
        hits = [h for h in (look_hit, entry_hit) if h is not None]
        hit = min(hits) if hits else None
        interested = hit is not None
        looker = (not interested) and bool(R)
        first_look = round(float(R[0][0]), 1) if R else None
        people.append({
            "track_id": int(t), "first_seen_s": round(float(ts[0]), 1), "last_seen_s": round(float(ts[-1]), 1),
            "longest_look_s": round(float(longest), 1), "interested": interested,
            "interest_decided_s": None if hit is None else round(float(hit), 1),
            "interest_reason": ("look+entered" if look_hit is not None and t_entry is not None else
                                "look" if look_hit is not None else
                                "entered" if entry_hit is not None else ""),
            "entered": t_entry is not None, "entry_s": None if t_entry is None else round(float(t_entry), 1),
            "looker": looker, "first_look_s": first_look,
            "category": ("interested_entered" if interested and t_entry is not None else
                         "interested_passed_by" if interested else
                         "looker_entered" if looker and t_entry is not None else
                         "looker_passed_by" if looker else
                         "no_look_entered" if t_entry is not None else "no_look_passed_by"),
        })
    summary = {"total_interested": sum(p["interested"] for p in people),
               "interested_entered": sum(p["category"] == "interested_entered" for p in people),
               "interested_passed_by": sum(p["category"] == "interested_passed_by" for p in people),
               "lookers_total": sum(p["looker"] for p in people),
               "lookers_entered": sum(p["category"] == "looker_entered" for p in people),
               "lookers_passed_by": sum(p["category"] == "looker_passed_by" for p in people),
               "no_look": sum(p["category"].startswith("no_look") for p in people),
               "people_in_walkway": len(people), "entered_total": sum(p["entered"] for p in people)}
    return people, summary


def main():
    ap = argparse.ArgumentParser()
    for k in ("tracks", "staff", "zones", "rules", "out_dir"):
        ap.add_argument("--" + k.replace("_", "-"), dest=k, required=True)
    a = ap.parse_args()
    d = np.load(a.tracks)
    per = json.loads(Path(a.staff).read_text())["per_track"]
    staff = {int(t) for t, v in per.items() if v["pred"] == "staff"}
    people, S = classify(d["rows"], d["kpts"], staff, json.loads(Path(a.zones).read_text())["entrance"],
                         json.loads(Path(a.rules).read_text()))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "task1_people.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(people[0]))
        w.writeheader()
        w.writerows(people)
    with open(out / "task1_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in S.items():
            w.writerow([k, v])
    print(S)


if __name__ == "__main__":
    main()
