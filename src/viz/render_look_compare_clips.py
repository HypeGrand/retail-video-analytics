"""Side-by-side clip reel: M1_face (left) vs M1 body-toward-store (right).

Only non-staff people whose foot point is in E_WALKWAY (the Task 1 area).
Per detection: FACE = nose + both eyes visible; BODY = shoulder-normal
direction within --angle deg of the direction to the nearest E_STORE point.
Segments: continuous runs (gaps <= 0.3 s merged) of one state:
  FACE only / BODY only / BOTH.
For review only: the --clip-min run length and --per-cat count just pick
which clips to show; they are not interest rules. Longest runs first.
Each clip: same frames twice, cropped around the person; left panel draws
face keypoints and the FACE verdict, right panel draws the body arrow, the
angle to the store and the BODY verdict.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling"))
from compare_orientation import KP_VIS, rule_head  # noqa: E402
from eval_interior_direction import head_centre, m1_direction  # noqa: E402
from eval_look_at_store import ang, nearest_on_poly  # noqa: E402

PW, PH = 640, 560  # panel size
YES, NO = (60, 200, 60), (60, 60, 230)


def put(img, text, org, color=(255, 255, 255), scale=0.6, th=1):
    cv2.putText(img, text, org, 0, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, 0, scale, color, th, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    for k in ("video", "tracks", "staff", "zones", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--angle", type=float, default=90.0)
    ap.add_argument("--per-cat", type=int, default=6)
    ap.add_argument("--clip-min", type=float, default=1.0)
    ap.add_argument("--clip-max", type=float, default=5.0)
    a = ap.parse_args()
    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    per = json.loads(Path(a.staff).read_text())["per_track"]
    staff = {int(t) for t, v in per.items() if v["pred"] == "staff"}
    Z = json.loads(Path(a.zones).read_text())["entrance"]
    store = [np.array(q, float) for q in Z["E_STORE"]]
    walk = [np.array(q, np.float32) for q in Z["E_WALKWAY"]]
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    FW, FH = int(cap.get(3)), int(cap.get(4))

    info = {}  # row index -> (face, body, angle, dir, head centre)
    state = defaultdict(list)  # track -> [(frame, state)]
    for i, r in enumerate(rows):
        t = int(r[1])
        if t in staff:
            continue
        foot = np.array([(r[2] + r[4]) / 2, r[5]])
        if not any(cv2.pointPolygonTest(q, (float(foot[0]), float(foot[1])), False) >= 0 for q in walk):
            continue
        kp = kpts[i]
        face = bool(rule_head(kp))
        hc = head_centre(r, kp)
        dv = m1_direction(kp)
        an = ang(dv, nearest_on_poly(foot, store) - hc)
        body = an is not None and an <= a.angle
        info[i] = (face, body, an, dv, hc)
        s = "BOTH" if face and body else "FACE only" if face else "BODY only" if body else None
        state[t].append((int(r[0]), s, i))

    segs = defaultdict(list)
    gap = int(0.3 * fps)
    for t, v in state.items():
        v.sort()
        cur = None
        for f, s, i in v:
            if cur and s == cur["s"] and f - cur["f1"] <= gap:
                cur["f1"] = f
            else:
                if cur and cur["s"]:
                    segs[cur["s"]].append(cur)
                cur = {"t": t, "s": s, "f0": f, "f1": f}
        if cur and cur["s"]:
            segs[cur["s"]].append(cur)
    order = ["FACE only", "BODY only", "BOTH"]
    pick = {}
    for c in order:
        L = [s for s in segs[c] if (s["f1"] - s["f0"]) / fps >= a.clip_min]
        L.sort(key=lambda s: s["f1"] - s["f0"], reverse=True)
        pick[c] = L[: a.per_cat]
        tot = sum((s["f1"] - s["f0"]) / fps for s in segs[c])
        print(f"{c:10s}: {len(segs[c])} runs, {tot:.0f} s total; showing {len(pick[c])}:",
              [(s["t"], round(s["f0"] / fps, 1), round((s["f1"] - s["f0"]) / fps, 1)) for s in pick[c]])

    by_tf = {(int(r[1]), int(r[0])): i for i, r in enumerate(rows)}
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * PW, PH + 60))

    def card(text, sub, n=int(1.5 * 30)):
        img = np.zeros((PH + 60, 2 * PW, 3), np.uint8)
        put(img, text, (40, PH // 2), (255, 255, 255), 1.2, 2)
        put(img, sub, (40, PH // 2 + 50), (200, 200, 200), 0.7, 1)
        for _ in range(n):
            vw.write(img)

    card("FACE (M1_face) vs BODY toward store (M1)", f"left = face rule, right = body rule (angle <= {a.angle:.0f} deg) | walkway, non-staff")
    for c in order:
        card(c, {"FACE only": "face visible, body NOT toward store",
                 "BODY only": "body toward store, face NOT visible",
                 "BOTH": "face visible AND body toward store"}[c])
        for s in pick[c]:
            t, f0 = s["t"], max(0, s["f0"] - int(0.5 * fps))
            f1 = min(s["f0"] + int(a.clip_max * fps), s["f1"] + int(0.5 * fps))
            ii = [by_tf[(t, f)] for f in range(f0, f1 + 1) if (t, f) in by_tf]
            B = rows[ii, 2:6]
            cx, cy = (B[:, 0].min() + B[:, 2].max()) / 2, (B[:, 1].min() + B[:, 3].max()) / 2
            h = max((B[:, 3] - B[:, 1]).max() * 1.8, (B[:, 2].max() - B[:, 0].min()) * PH / PW * 1.2, 120)
            w = h * PW / PH
            x0, y0 = int(np.clip(cx - w / 2, 0, max(FW - w, 0))), int(np.clip(cy - h / 2, 0, max(FH - h, 0)))
            sc = PH / h
            cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
            last = None
            for f in range(f0, f1 + 1):
                ok, img = cap.read()
                if not ok:
                    break
                if (t, f) in by_tf:
                    last = by_tf[(t, f)]
                crop = img[y0:y0 + int(h), x0:x0 + int(w)]
                crop = cv2.resize(crop, (PW, PH), interpolation=cv2.INTER_CUBIC)
                L, R = crop.copy(), crop.copy()
                if last is not None and last in info:
                    r, kp = rows[last], kpts[last]
                    face, body, an, dv, hc = info[last]
                    P = lambda p: (int((p[0] - x0) * sc), int((p[1] - y0) * sc))
                    bx = (P(r[2:4]), P(r[4:6]))
                    cv2.rectangle(L, *bx, YES if face else NO, 2)
                    cv2.rectangle(R, *bx, YES if body else NO, 2)
                    for j in (0, 1, 2, 3, 4):
                        if kp[j, 2] > KP_VIS:
                            cv2.circle(L, P(kp[j, :2]), 5, (255, 255, 0), -1)
                    for j in (5, 6):
                        if kp[j, 2] > KP_VIS:
                            cv2.circle(R, P(kp[j, :2]), 6, (255, 0, 255), -1)
                    if dv is not None:
                        Lh = 0.5 * (r[5] - r[3])
                        cv2.arrowedLine(R, P(hc), P(hc + dv * Lh), YES if body else NO, 3, cv2.LINE_AA, tipLength=0.3)
                    put(L, f"FACE: {'YES' if face else 'no'}", (14, PH - 20), YES if face else NO, 0.9, 2)
                    put(R, f"BODY: {'YES' if body else 'no'}  {'' if an is None else f'{an:.0f} deg to store'}",
                        (14, PH - 20), YES if body else NO, 0.9, 2)
                out = np.zeros((PH + 60, 2 * PW, 3), np.uint8)
                out[60:, :PW], out[60:, PW:] = L, R
                cv2.line(out, (PW, 60), (PW, PH + 60), (255, 255, 255), 2)
                put(out, f"{c} | #{t} | t={f / fps:.1f}s", (14, 40), (255, 255, 255), 0.8, 2)
                put(out, "M1_face", (PW - 130, 40), (255, 255, 0), 0.7)
                put(out, "M1 body -> store", (2 * PW - 230, 40), (255, 0, 255), 0.7)
                vw.write(out)
    vw.release()


if __name__ == "__main__":
    main()
