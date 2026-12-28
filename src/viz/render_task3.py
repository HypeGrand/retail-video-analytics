"""Simple Task 3 video: staff = orange, customer = blue, interacting = green,
non-customer = grey. A person becomes a customer from the first frame their
foot point is inside E_STORE (configs/zones.json); before that, and if they
never enter, they are drawn grey.

Interaction sessions use the chosen rules (configs/task3_interaction_rules.json)
applied to the staff-customer pair series from export_interaction_features.py:
distance <= max_dist, both facing angles <= max_angle, one partner at a time
(nearest wins), gaps <= session_gap
merged, kept if duration >= min_duration. Both people of an active session are
drawn green with an INTERACT label. Top-left shows sessions so far and the
running average per staff instance (instances = staff tracker IDs seen so far).
Detections every `stride` frames are held between.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

CUST, STAFF, INTER, PASS = (230, 140, 40), (0, 140, 255), (60, 200, 60), (170, 170, 170)  # BGR


def put(img, text, org, color, scale=0.5, th=1):
    cv2.putText(img, text, org, 0, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, 0, scale, color, th, cv2.LINE_AA)


def staff_identity(rules, tid):
    """Staff instance a staff track belongs to.

    "track"        : one instance per tracker ID.
    "reid_gallery" : every track recognised against the staff gallery is the
                     gallery's staff member (the store has ONE staff member,
                     so all staff tracks -> "Staff 1"). Re-ID allows
                     re-identification; it also fixes tracker fragmentation:
                     the staff member stands at the counter on the bottom
                     frame edge, where the tracker keeps losing and re-finding
                     them while they never leave the view (23 track IDs).
    """
    mode = (rules.get("staff_identity") or {}).get("mode", "track")
    return "Staff 1" if mode == "reid_gallery" else f"#{tid}"


def sessions(features, rules):
    r = rules["interaction"]
    d, T, g = r["max_dist_body_heights"], r["min_duration_s"], r["session_gap_merge_s"]
    A = (r.get("facing_required") or {}).get("max_angle_deg")
    dt = features["stride_s"]
    # 1) samples that pass distance + facing
    cand = defaultdict(list)  # t -> [(d, staff, cust)]
    for p in features["pairs"]:
        for x in p["seq"]:
            ok = x[1] <= d
            if A is not None:
                ok = ok and x[6] is not None and x[7] is not None and x[6] <= A and x[7] <= A
            if ok:
                cand[round(x[0], 2)].append((x[1], staff_identity(rules, p["staff"]), p["cust"]))
    # 2) one partner at a time: at each moment pair people greedily by
    #    smallest distance, so a staff member serves only their nearest
    #    customer and a customer is served by only their nearest staff.
    keep = defaultdict(list)  # (staff, cust) -> [t]
    for t, lst in cand.items():
        used = set()
        for dd, s, c in sorted(lst):
            if ("s", s) in used or ("c", c) in used:
                continue
            used |= {("s", s), ("c", c)}
            keep[(s, c)].append(t)
    out = []
    for (s, c), ts in keep.items():
        iv = []
        for t in sorted(ts):
            if True:
                x = [t]
                if iv and x[0] - iv[-1][1] <= g + 1e-6:
                    iv[-1][1] = x[0] + dt
                else:
                    iv.append([x[0], x[0] + dt])
        out += [(s, c, a, b) for a, b in iv if b - a >= T - 1e-6]
    return sorted(out, key=lambda s: s[2])


def main():
    ap = argparse.ArgumentParser()
    for k in ("video", "tracks", "staff", "features", "rules", "zones", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--stride", type=int, default=3)
    a = ap.parse_args()

    rows = np.load(a.tracks)["rows"]
    per = json.loads(Path(a.staff).read_text())["per_track"]
    is_staff = {int(t) for t, v in per.items() if v["pred"] == "staff"}
    F = json.loads(Path(a.features).read_text().split("=", 1)[1].rstrip().rstrip(";"))
    S = sessions(F, json.loads(Path(a.rules).read_text()))
    print(f"{len(S)} sessions:", [(s, c, round(t0, 1), round(t1 - t0, 1)) for s, c, t0, t1 in S])

    store = [np.array(q, np.float32) for q in json.loads(Path(a.zones).read_text())["entrance"]["E_STORE"]]
    entered = {}
    for r in rows:
        tid = int(r[1])
        if tid not in entered and any(cv2.pointPolygonTest(q, (float((r[2] + r[4]) / 2), float(r[5])), False) >= 0 for q in store):
            entered[tid] = int(r[0])
    by_f = defaultdict(list)
    for r in rows:
        by_f[int(r[0])].append(r)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(3)), int(cap.get(4))
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    f, cur, seen_staff = 0, [], set()
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if f in by_f:
            cur = by_f[f]
        t = f / fps
        active = [s for s in S if s[2] <= t < s[3]]
        inter = {}
        for s, c, _, _ in active:
            inter.setdefault(s, []).append(c)
            inter.setdefault(c, []).append(s)
        for r in cur:
            tid = int(r[1])
            x1, y1, x2, y2 = map(int, r[2:6])
            st = tid in is_staff
            if st:
                seen_staff.add(tid)
            if tid in inter:
                col, lab = INTER, f"INTERACT {'staff' if st else 'customer'} #{tid}"
            else:
                if st:
                    col, lab = STAFF, f"staff #{tid}"
                elif tid in entered and f >= entered[tid]:
                    col, lab = CUST, f"customer #{tid}"
                else:
                    col, lab = PASS, f"non-customer #{tid}"
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 3 if tid in inter else 2)
            put(img, lab, (x1, max(16, y1 - 6)), col, 0.55, 2 if tid in inter else 1)
        for s, c, _, _ in active:
            bs = next((r for r in cur if int(r[1]) == s), None)
            bc = next((r for r in cur if int(r[1]) == c), None)
            if bs is not None and bc is not None:
                cv2.line(img, (int((bs[2] + bs[4]) / 2), int(bs[5])), (int((bc[2] + bc[4]) / 2), int(bc[5])), INTER, 2, cv2.LINE_AA)
        done = sum(1 for s in S if s[2] <= t)
        n = max(len(seen_staff), 1)
        cv2.rectangle(img, (8, 8), (470, 72), (0, 0, 0), -1)
        put(img, f"Interaction sessions so far: {done}", (16, 32), (255, 255, 255), 0.6, 1)
        put(img, f"Avg per staff instance: {done / n:.2f}  ({len(seen_staff)} staff)", (16, 60), (255, 255, 255), 0.6, 1)
        vw.write(img)
        f += 1
    vw.release()


if __name__ == "__main__":
    main()
