"""Compare two "looking at the store" rules on the entrance video.

Per non-staff person and detection:
  FACE : M1_face, nose + both eyes visible (face toward the camera).
  BODY : M1 body direction (shoulder normal, sign from face cues) within
         --angle deg of the direction to the nearest point of E_STORE.
Box colour: green = BODY yes, red = FACE yes but BODY no (the suspected
false "look"), white = neither / BODY only grey text. Staff are drawn orange.
Detections every `stride` frames are held between.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling"))
from compare_orientation import rule_head  # noqa: E402
from eval_interior_direction import head_centre, m1_direction  # noqa: E402
from eval_look_at_store import ang, nearest_on_poly  # noqa: E402

STAFF, BODY, FACEONLY, NONE = (0, 140, 255), (60, 200, 60), (60, 60, 230), (230, 230, 230)


def put(img, text, org, color, scale=0.5, th=1):
    cv2.putText(img, text, org, 0, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, 0, scale, color, th, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    for k in ("video", "tracks", "staff", "zones", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--angle", type=float, default=90.0, help="a-priori cut for BODY")
    a = ap.parse_args()
    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    per = json.loads(Path(a.staff).read_text())["per_track"]
    staff = {int(t) for t, v in per.items() if v["pred"] == "staff"}
    store = [np.array(q, float) for q in json.loads(Path(a.zones).read_text())["entrance"]["E_STORE"]]
    walk = [np.array(q, np.float32) for q in json.loads(Path(a.zones).read_text())["entrance"]["E_WALKWAY"]]
    by_f = defaultdict(list)
    for i, r in enumerate(rows):
        by_f[int(r[0])].append(i)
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
            cur = []
            for i in by_f[f]:
                r, kp = rows[i], kpts[i]
                tid = int(r[1])
                foot = np.array([(r[2] + r[4]) / 2, r[5]])
                if tid in staff:
                    cur.append((r, STAFF, f"staff #{tid}", None))
                    continue
                face = bool(rule_head(kp))
                hc = head_centre(r, kp)
                dvec = m1_direction(kp)
                an = ang(dvec, nearest_on_poly(foot, store) - hc)
                body = an is not None and an <= a.angle
                inw = any(cv2.pointPolygonTest(q, (float(foot[0]), float(foot[1])), False) >= 0 for q in walk)
                col = BODY if body else (FACEONLY if face else NONE)
                lab = f"#{tid} FACE {'Y' if face else 'n'} | BODY {'Y' if body else 'n'} {'' if an is None else f'{an:.0f}deg'}"
                arrow = None
                if dvec is not None:
                    L = 0.5 * (r[5] - r[3])
                    arrow = ((int(hc[0]), int(hc[1])), (int(hc[0] + dvec[0] * L), int(hc[1] + dvec[1] * L)))
                cur.append((r, col if inw else tuple(int(c * 0.6) for c in col), lab + ("" if inw else " (not walkway)"), arrow))
        for r, col, lab, arrow in cur:
            x1, y1, x2, y2 = map(int, r[2:6])
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            put(img, lab, (x1, max(16, y1 - 6)), col, 0.45)
            if arrow:
                cv2.arrowedLine(img, arrow[0], arrow[1], col, 2, cv2.LINE_AA, tipLength=0.3)
        cv2.rectangle(img, (8, 8), (640, 78), (0, 0, 0), -1)
        put(img, "FACE = nose+eyes visible (M1_face)   BODY = body toward store (M1, <= %d deg)" % a.angle, (16, 30), (255, 255, 255), 0.5)
        put(img, "green: BODY yes   red: FACE yes, BODY no   white: neither   orange: staff", (16, 58), (255, 255, 255), 0.5)
        vw.write(img)
        f += 1
    vw.release()


if __name__ == "__main__":
    main()
