"""Task 3 CSVs: one row per staff instance (incl. zero sessions) + sessions list.

staff instance = render_task3.staff_identity(): with "reid_gallery" all
staff tracks are the store's one staff member ("Staff 1"); with "track" one
instance per tracker ID. The tracker IDs behind each instance are listed.
Sessions use the chosen rules via render_task3.sessions().
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "viz"))
from render_task3 import sessions, staff_identity  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ("features", "rules", "out_dir"):
        ap.add_argument("--" + k.replace("_", "-"), dest=k, required=True)
    a = ap.parse_args()
    F = json.loads(Path(a.features).read_text().split("=", 1)[1].rstrip().rstrip(";"))
    rules = json.loads(Path(a.rules).read_text())
    S = sessions(F, rules)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = Counter(s for s, _, _, _ in S)
    inst = {}
    for s in sorted(F["staff"], key=lambda x: x["t0"]):
        i = inst.setdefault(staff_identity(rules, s["track_id"]), {"tracks": [], "t0": s["t0"], "t1": s["t1"]})
        i["tracks"].append(s["track_id"])
        i["t0"], i["t1"] = min(i["t0"], s["t0"]), max(i["t1"], s["t1"])
    staff = list(inst)
    with open(out / "task3_staff_interactions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["staff_instance", "tracker_ids", "first_seen_s", "last_seen_s", "interaction_sessions"])
        for k in staff:
            i = inst[k]
            w.writerow([k, " ".join(map(str, i["tracks"])), round(i["t0"], 1), round(i["t1"], 1), n.get(k, 0)])
        avg = len(S) / max(len(staff), 1)
        w.writerow([])
        w.writerow(["TOTAL_STAFF_INSTANCES", len(staff), "", "", ""])
        w.writerow(["TOTAL_SESSIONS", len(S), "", "", ""])
        w.writerow(["AVG_SESSIONS_PER_STAFF", round(avg, 3), "", "", ""])
    with open(out / "task3_sessions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session_id", "staff_instance", "customer_track_id", "start_s", "end_s", "duration_s"])
        for k, (s, c, t0, t1) in enumerate(S, 1):
            w.writerow([k, s, c, round(t0, 1), round(t1, 1), round(t1 - t0, 1)])
    print(f"staff instances {len(staff)} | sessions {len(S)} | avg {avg:.3f}")


if __name__ == "__main__":
    main()
