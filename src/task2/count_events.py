"""Task 2: shelf interest per shelf (A-D) from the attention features.

Rules (configs/task2_interest_rules.json, set by me):
  1. attention = the shelf a detection attends (wrist in the shelf polygon,
     else WHENet head ray hits it); a look = consecutive attending detections
     of one track, bridging detector flicker <= dropout_tolerance_s (0.5 s);
  2. radius: a STAY at shelf X = the time a person's foot point is within
     near_body_heights x body height of X (gaps <= 0.5 s bridged). Looks only
     count while the person is inside that radius;
  3. INTERESTED: inside one stay, the person looks at X without stopping for
     >= min_interest_s (3 s). Counted once, at the moment that look reaches
     3 s (causal: works live);
  4. after that, while the person stays inside the radius, every new look at
     X is labelled interested again straight away (no new 3 s needed) and its
     time is added to the same event's interest time (stopwatch). It is not a
     new count;
  5. leaving the radius ends the stay: coming back needs a new continuous
     look to be interested again (a new event);
  6. LOOKER: a stay with looks at X but none reaching 3 s.
Each shelf is evaluated on its own (a person can be near two shelves).
Writes outputs/csv/task2_shelf_interest.csv (per shelf: interested events,
total interest time, looker stays), task2_events.csv (every interested event)
and task2_lookers.csv (every looker stay).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling"))
from build_shelf_samples import shelf_polys  # noqa: E402
from look_distribution import DT, episodes  # noqa: E402

SHELVES = "ABCD"


def shelf_dist(polys, x, y):
    """Pixels from point to the shelf polygon (0 inside)."""
    return max(0.0, min(-cv2.pointPolygonTest(p, (float(x), float(y)), True) for p in polys))


def stays(F, rules, zones_path):
    """All stays with at least one look, labelled 'interested' or 'looker'."""
    sh = shelf_polys(zones_path)
    k = rules["episode_end"]["near_body_heights"]
    T = rules["min_interest_s"]
    gap = rules["fixed_constants"]["dropout_tolerance_s"]
    out = []
    for tid, seq in F["tracks"].items():
        for s in SHELVES:
            # 1) stays inside the radius of s
            runs, cur, last = [], None, None
            for r in seq:
                if shelf_dist(sh[s], r[5], r[6]) <= k * (r[10] - r[8]):
                    if cur is not None and r[0] - last <= gap + DT + 1e-6:
                        cur.append(r)
                    else:
                        cur = [r]
                        runs.append(cur)
                    last = r[0]
            for run in runs:
                # 2) looks at s inside the stay
                eps, e = [], None
                for r in run:
                    if r[1] != s:
                        continue
                    if e is not None and r[0] - e[1] <= gap + 1e-6:
                        e[1] = r[0]
                    else:
                        e = [r[0], r[0]]
                        eps.append(e)
                if not eps:
                    continue
                eps = [(round(x, 2), round(y + DT, 2)) for x, y in eps]
                first = next((i for i, (x, y) in enumerate(eps) if y - x >= T - 1e-6), None)
                if first is None:
                    out.append({"track_id": int(tid), "shelf": s, "label": "looker",
                                "start_s": eps[0][0], "end_s": eps[-1][1], "looks": len(eps),
                                "looked_s": round(sum(y - x for x, y in eps), 1),
                                "longest_look_s": round(max(y - x for x, y in eps), 1),
                                "counted_at_s": None, "_eps": eps, "_segs": []})
                    continue
                segs = eps[first:]
                out.append({"track_id": int(tid), "shelf": s, "label": "interested",
                            "start_s": segs[0][0], "end_s": segs[-1][1], "looks": len(segs),
                            "attended_s": round(sum(y - x for x, y in segs), 1),
                            "counted_at_s": round(segs[0][0] + T, 1), "_eps": eps, "_segs": segs})
    return sorted(out, key=lambda x: x["counted_at_s"] if x["counted_at_s"] is not None else x["start_s"])


def events(F, rules, zones_path):
    """Interested events only (the Task 2 count)."""
    return [x for x in stays(F, rules, zones_path) if x["label"] == "interested"]


def main():
    ap = argparse.ArgumentParser()
    for k in ("features", "rules", "zones", "out_dir"):
        ap.add_argument("--" + k.replace("_", "-"), dest=k, required=True)
    a = ap.parse_args()
    F = json.loads(Path(a.features).read_text())
    R = json.loads(Path(a.rules).read_text())
    st = stays(F, R, a.zones)
    ev = [x for x in st if x["label"] == "interested"]
    lk = [x for x in st if x["label"] == "looker"]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows, cols in (("task2_events.csv", ev, ["track_id", "shelf", "start_s", "end_s", "looks", "attended_s", "counted_at_s"]),
                             ("task2_lookers.csv", lk, ["track_id", "shelf", "start_s", "end_s", "looks", "looked_s", "longest_look_s"])):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    with open(out / "task2_shelf_interest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["shelf", "interest_events", "total_interest_time_s", "looker_stays"])
        for s in SHELVES:
            w.writerow([s, sum(e["shelf"] == s for e in ev),
                        round(sum(e["attended_s"] for e in ev if e["shelf"] == s), 1),
                        sum(e["shelf"] == s for e in lk)])
        w.writerow(["TOTAL", len(ev), round(sum(e["attended_s"] for e in ev), 1), len(lk)])
    print({s: sum(e["shelf"] == s for e in ev) for s in SHELVES}, "interested", len(ev),
          "| lookers", {s: sum(e["shelf"] == s for e in lk) for s in SHELVES}, len(lk))


if __name__ == "__main__":
    main()
