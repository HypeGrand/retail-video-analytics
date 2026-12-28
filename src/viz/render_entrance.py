"""Final entrance video: Task 1 (interest) + Task 3 (staff interactions).

Colours (BGR):
  staff          orange
  customer       blue   (non-staff, from the moment they entered E_STORE)
  passer-by      grey   (non-staff, not entered)
  INTERESTED     magenta label/box for a walkway person once the Task 1 rule
                 fires (face visible >= threshold), until they leave/enter
  LOOKER         cyan label for a walkway person who looked (< threshold)
  INTERACT       green  (staff + customer in an active Task 3 session)
Panels: Task 1 running counts (interested, of which entered / passed by),
Task 3 running sessions, per-staff session counts, running average.
"Passed by" is counted when an interested person's track ends without entry.
Each staff box shows that staff instance's cumulative session count.
After the last frame a FINAL RESULTS card is held for FINAL_HOLD_S seconds:
it shows the final numbers exactly as written to the CSVs (people still in
view at the end are resolved there: not entered = passed by).
Detections every `stride` frames are held between.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "task1"))
from render_task3 import sessions, staff_identity  # noqa: E402
from classify_interest import classify  # noqa: E402

STAFF, CUST, PASS, INT, INTER = (0, 140, 255), (230, 140, 40), (170, 170, 170), (220, 60, 220), (60, 200, 60)
LOOK = (230, 230, 0)
FINAL_HOLD_S = 5  # long enough to read the final card; CSV values must match the video


def put(img, text, org, color=(255, 255, 255), scale=0.55, th=1):
    cv2.putText(img, text, org, 0, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, 0, scale, color, th, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    for k in ("video", "tracks", "staff", "zones", "t1_rules", "t3_features", "t3_rules", "out"):
        ap.add_argument("--" + k.replace("_", "-"), dest=k, required=True)
    a = ap.parse_args()
    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    per = json.loads(Path(a.staff).read_text())["per_track"]
    staff = {int(t) for t, v in per.items() if v["pred"] == "staff"}
    Z = json.loads(Path(a.zones).read_text())["entrance"]
    people, T1 = classify(rows, kpts, staff, Z, json.loads(Path(a.t1_rules).read_text()))
    P = {p["track_id"]: p for p in people}
    F = json.loads(Path(a.t3_features).read_text().split("=", 1)[1].rstrip().rstrip(";"))
    R3 = json.loads(Path(a.t3_rules).read_text())
    S = sessions(F, R3)  # (staff instance, customer, t0, t1)
    ident = {t: staff_identity(R3, t) for t in staff}
    store = [np.array(q, np.float32) for q in Z["E_STORE"]]
    entered_at = {}
    for r in rows:
        t = int(r[1])
        if t not in staff and t not in entered_at and any(
                cv2.pointPolygonTest(q, (float((r[2] + r[4]) / 2), float(r[5])), False) >= 0 for q in store):
            entered_at[t] = r[0]
    last_seen = {int(t): rows[rows[:, 1] == t, 0].max() for t in np.unique(rows[:, 1])}
    staff_first = {}  # staff instance -> first frame seen
    for t in staff:
        if (rows[:, 1] == t).any():
            k = ident[t]
            staff_first[k] = min(staff_first.get(k, 1e12), rows[rows[:, 1] == t, 0].min())

    by_f = defaultdict(list)
    for r in rows:
        by_f[int(r[0])].append(r)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(3)), int(cap.get(4))
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    f, cur = 0, []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if f in by_f:
            cur = by_f[f]
        t = f / fps
        active = [s for s in S if s[2] <= t < s[3]]
        inter, links = set(), []
        for s, c, _, _ in active:
            bc = next((r for r in cur if int(r[1]) == c), None)
            cand = [r for r in cur if int(r[1]) in staff and ident[int(r[1])] == s]
            if bc is None or not cand:
                continue
            # the instance's box drawn as interacting = its track nearest the customer
            bs = min(cand, key=lambda r: abs((r[2] + r[4]) / 2 - (bc[2] + bc[4]) / 2) + abs(r[5] - bc[5]))
            inter |= {int(bs[1]), c}
            links.append((bs, bc))
        for r in cur:
            tid = int(r[1])
            x1, y1, x2, y2 = map(int, r[2:6])
            p = P.get(tid)
            if tid in staff:
                n_s = sum(1 for q in S if q[0] == ident[tid] and q[2] <= t)
                col, lab = STAFF, f"{ident[tid]} (#{tid}) [{n_s} sess]"
            elif tid in entered_at and f >= entered_at[tid]:
                col, lab = CUST, f"customer #{tid}"
            else:
                col, lab = PASS, f"#{tid}"
            if p and p["interested"] and t >= p["interest_decided_s"]:
                lab += " INTERESTED"
                if col == PASS:
                    col = INT
            elif p and p["looker"] and t >= p["first_look_s"] and not (p["entered"] and t >= p["entry_s"]):
                lab += " LOOKER"
                if col == PASS:
                    col = LOOK
            if tid in inter:
                col, lab = INTER, "INTERACT " + lab
            thick = 3 if (tid in inter or col == INT) else 2
            cv2.rectangle(img, (x1, y1), (x2, y2), col, thick)
            put(img, lab, (x1, max(16, y1 - 6)), col, 0.5, 2 if thick == 3 else 1)
        for bs, bc in links:
            if True:
                cv2.line(img, (int((bs[2] + bs[4]) / 2), int(bs[5])), (int((bc[2] + bc[4]) / 2), int(bc[5])), INTER, 2, cv2.LINE_AA)
        # Task 1 running counts
        ti = [q for q in people if q["interested"] and q["interest_decided_s"] <= t]
        te = [q for q in ti if q["entered"] and q["entry_s"] <= t]
        tp = [q for q in ti if not q["entered"] and last_seen[q["track_id"]] / fps <= t]
        tl = [q for q in people if q["looker"] and q["first_look_s"] <= t]
        # Task 3 running counts
        done = [s for s in S if s[3] <= t or s[2] <= t]
        seen_staff = [s for s, f0 in staff_first.items() if f0 <= f]
        n_by = Counter(s for s, _, _, _ in done)
        cv2.rectangle(img, (8, 8), (560, 176), (0, 0, 0), -1)
        put(img, "TASK 1  outside interest", (16, 30), (255, 255, 255), 0.6, 2)
        put(img, f"Interested: {len(ti)}   entered: {len(te)}   passed by: {len(tp)}", (16, 56), INT, 0.6, 1)
        put(img, f"Lookers (< threshold): {len(tl)}", (16, 82), LOOK, 0.6, 1)
        put(img, "TASK 3  staff interactions", (16, 114), (255, 255, 255), 0.6, 2)
        put(img, f"Sessions: {len(done)}   staff instances: {len(seen_staff)}   "
                 f"avg: {len(done) / max(len(seen_staff), 1):.3f}", (16, 140), INTER, 0.6, 1)
        busy = ", ".join(f"{s}: {n}" for s, n in sorted(n_by.items()))
        put(img, f"per staff: {busy or '-'}", (16, 166), (220, 220, 220), 0.45, 1)
        vw.write(img)
        last = img
        f += 1
    # FINAL RESULTS card (same numbers as outputs/csv/task1_summary.csv and task3_staff_interactions.csv)
    card = (last * 0.25).astype(np.uint8)
    cv2.rectangle(card, (20, 30), (1000, 500), (0, 0, 0), -1)  # solid panel: hides the running-count panel underneath
    n_staff = len(staff_first)
    n_by = Counter(q[0] for q in S)
    lines = [("FINAL RESULTS", (255, 255, 255), 1.0, 2),
             ("TASK 1  store interest and conversion", (255, 255, 255), 0.7, 2),
             (f"Total Interested: {T1['total_interested']}", INT, 0.8, 2),
             (f"Interested Entered: {T1['interested_entered']}", INT, 0.8, 2),
             (f"Interested Passed By: {T1['interested_passed_by']}", INT, 0.8, 2),
             ("TASK 3  staff-customer interaction", (255, 255, 255), 0.7, 2),
             (f"Staff instances: {n_staff}   Interaction sessions: {len(S)}", INTER, 0.8, 2),
             (f"Average sessions per staff: {len(S)} / {n_staff} = {len(S) / max(n_staff, 1):.3f}", INTER, 0.8, 2),
             ]
    per = [f"{k}: {n_by.get(k, 0)}" for k in sorted(staff_first)]
    for i in range(0, len(per), 12):  # 12 per line keeps the list inside 1280 px
        lines.append((("sessions per staff: " if i == 0 else "    ") + ", ".join(per[i:i + 12]), (230, 230, 230), 0.55, 1))
    y = 70
    for text, col, sc, th in lines:
        if text.startswith("TASK"):
            y += 18
        put(card, text, (40, y), col, sc, th)
        y += int(46 * sc) + 6
    for _ in range(int(FINAL_HOLD_S * fps)):
        vw.write(card)
    vw.release()


if __name__ == "__main__":
    main()
