"""Final interior video: Task 2 per-shelf customer interest.

Drawn per frame:
  - shelves A-D outlined with their letter and cumulative interested count;
  - every tracked person (grey box + ID);
  - a person looking at a shelf (inside its radius):
      * LOOKER while the current look is shorter than min_interest_s: thin
        box in the shelf colour, "#id Shelf X looker 1.2 s";
      * INTERESTED once a continuous look reaches min_interest_s: thick box,
        line from the head to the shelf, "#id Shelf X interested 00:12" =
        stopwatch of the event's interest time. While the person stays in
        the radius, every new look is interested straight away and the
        stopwatch continues (paused between looks);
  - top-left panel: per shelf interested events, interest-time stopwatch and
    looker stays;
  - after the last frame a FINAL RESULTS card (same numbers as
    outputs/csv/task2_shelf_interest.csv) is held for FINAL_HOLD_S seconds.
Detections exist every 3rd frame and are held in between.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "task2"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling"))
from build_shelf_samples import shelf_polys  # noqa: E402
from count_events import SHELVES, stays  # noqa: E402

COL = {"A": (60, 200, 60), "B": (230, 140, 40), "C": (220, 60, 220), "D": (0, 170, 255)}
GREY = (170, 170, 170)
FINAL_HOLD_S = 5  # long enough to read the final card


def attended(e, t):
    """Seconds of attention inside event e up to time t."""
    return sum(max(0.0, min(y, t) - x) for x, y in e["_segs"] if x < t)


def clock(sec):
    m, s = divmod(int(sec), 60)
    return f"{m:02d}:{s:02d}"


def put(img, text, org, color=(255, 255, 255), scale=0.55, th=1):
    cv2.putText(img, text, org, 0, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, 0, scale, color, th, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    for k in ("video", "tracks", "features", "rules", "zones", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    F = json.loads(Path(a.features).read_text())
    R = json.loads(Path(a.rules).read_text())
    T = R["min_interest_s"]
    st = stays(F, R, a.zones)
    ev = [x for x in st if x["label"] == "interested"]
    lk = [x for x in st if x["label"] == "looker"]
    sh = {k: v for k, v in shelf_polys(a.zones).items() if k in SHELVES}
    centre = {k: np.vstack(v).mean(0) for k, v in sh.items()}
    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    by_f = defaultdict(list)
    for r, kp in zip(rows, kpts):
        by_f[int(r[0])].append((r, kp))
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(3)), int(cap.get(4))
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    f, cur, last = 0, [], None
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if f in by_f:
            cur = by_f[f]
        t = f / fps
        counts = {s: sum(e["shelf"] == s and e["counted_at_s"] <= t for e in ev) for s in SHELVES}
        itime = {s: sum(attended(e, t) for e in ev if e["shelf"] == s and e["counted_at_s"] <= t) for s in SHELVES}
        # a looker is only known when the stay ends (until then it can still become interested)
        lcount = {s: sum(e["shelf"] == s and e["end_s"] <= t for e in lk) for s in SHELVES}
        over = img.copy()
        for s, polys in sh.items():
            for p in polys:
                cv2.polylines(over, [p.astype(np.int32)], True, COL[s], 2, cv2.LINE_AA)
        img = cv2.addWeighted(over, 0.8, img, 0.2, 0)
        for s in sh:
            c = centre[s].astype(int)
            put(img, f"{s}: {counts[s]}", (int(c[0]) - 20, int(c[1])), COL[s], 0.7, 2)
        # per person: the stay they are looking in now; an interested event
        # (after it was counted) also stays shown between looks
        show = {}
        for e in st:
            if not (e["_eps"][0][0] <= t <= e["end_s"] + 1e-6):
                continue
            look = next(((x, y) for x, y in e["_eps"] if x <= t < y), None)
            inter = e["label"] == "interested" and t >= e["counted_at_s"] - 1e-6
            if look is None and not inter:
                continue
            pri = (inter, look is not None)
            if e["track_id"] not in show or pri > show[e["track_id"]][0]:
                show[e["track_id"]] = (pri, e, look, inter)
        for r, kp in cur:
            tid = int(r[1])
            x1, y1, x2, y2 = map(int, r[2:6])
            if tid not in show:
                cv2.rectangle(img, (x1, y1), (x2, y2), GREY, 1)
                put(img, f"#{tid}", (x1, max(14, y1 - 5)), GREY, 0.45, 1)
                continue
            _, e, look, inter = show[tid]
            s, col = e["shelf"], COL[e["shelf"]]
            if inter:
                head = kp[0, :2] if kp[0, 2] > 0.3 else np.array([(x1 + x2) / 2, y1 + 0.1 * (y2 - y1)])
                if look is not None:
                    cv2.line(img, tuple(head.astype(int)), tuple(centre[s].astype(int)), col, 3, cv2.LINE_AA)
                cv2.rectangle(img, (x1, y1), (x2, y2), col, 3)
                put(img, f"#{tid} Shelf {s} interested {clock(attended(e, t))}", (x1, max(14, y1 - 5)), col, 0.55, 2)
            else:
                cv2.rectangle(img, (x1, y1), (x2, y2), col, 1)
                put(img, f"#{tid} Shelf {s} looker {t - look[0]:.1f} s", (x1, max(14, y1 - 5)), col, 0.5, 1)
        cv2.rectangle(img, (8, 8), (470, 172), (0, 0, 0), -1)
        put(img, "TASK 2  shelf interest", (16, 30), (255, 255, 255), 0.6, 2)
        put(img, "interested   time    lookers", (120, 52), (220, 220, 220), 0.45, 1)
        for i, s in enumerate(SHELVES):
            yy = 76 + 22 * i
            put(img, f"Shelf {s}:", (16, yy), COL[s], 0.6, 1)
            put(img, f"{counts[s]:>3d}", (140, yy), COL[s], 0.6, 1)
            put(img, clock(itime[s]), (215, yy), COL[s], 0.6, 1)
            put(img, f"{lcount[s]:>3d}", (318, yy), COL[s], 0.6, 1)
        put(img, f"interested = looks >= {T:g} s without stopping, inside the radius", (16, 164), (220, 220, 220), 0.4, 1)
        vw.write(img)
        last = img
        f += 1
    card = (last * 0.25).astype(np.uint8)
    cv2.rectangle(card, (20, 30), (1060, 420), (0, 0, 0), -1)
    put(card, "FINAL RESULTS", (40, 75), (255, 255, 255), 1.0, 2)
    put(card, "TASK 2  customer interest per shelf", (40, 125), (255, 255, 255), 0.7, 2)
    for i, s in enumerate(SHELVES):
        n = sum(e["shelf"] == s for e in ev)
        tt = sum(e["attended_s"] for e in ev if e["shelf"] == s)
        nl = sum(e["shelf"] == s for e in lk)
        put(card, f"Shelf {s}: interested {n}   time {clock(tt)}   lookers {nl}", (40, 175 + 45 * i), COL[s], 0.9, 2)
    put(card, f"Total: interested {len(ev)}   time {clock(sum(e['attended_s'] for e in ev))}   lookers {len(lk)}",
        (40, 175 + 45 * 4), (255, 255, 255), 0.9, 2)
    for _ in range(int(FINAL_HOLD_S * fps)):
        vw.write(card)
    vw.release()
    print("written", a.out)


if __name__ == "__main__":
    main()
