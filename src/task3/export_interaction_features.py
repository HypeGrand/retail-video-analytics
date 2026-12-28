"""Task 3: staff-customer pair series for the interaction explorer.

Staff = tracks predicted staff (DINOv2 staff DB + chosen thresholds,
work/staff_db_all_dinov2/pred_user.json); every other track is a customer.
For every staff track and customer track seen in the same processed frame
(stride 3 = 0.1 s):
  d   foot-point distance divided by the mean box height of the two people
      ("body heights"), a scale-free proximity measure for a perspective camera
  vs  staff foot speed, vc customer foot speed (body heights per second, 1 s
      centred window)
  hs  staff head toward camera (M1), hc customer head toward camera (M1)
  as  angle (deg) between the staff body direction and the direction to the
      customer; ac the same for the customer towards the staff. Body
      direction = normal to the shoulder line, sign from the M1 face/shoulder
      rules (m1_direction). None when shoulders are not visible.
  wr  closest wrist-to-wrist distance between the two people, in body
      heights. None when either person has no visible wrist.
Only pairs that come within MAX_D body heights at least once are kept, to keep
the file small; MAX_D is a data-size cap, not an interaction rule.
Staff-track summaries (first/last time and position) are exported so the
explorer can chain fragmented staff IDs with chosen gap/distance limits.
No interaction rule is applied here.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling"))
from compare_orientation import KP_VIS, rule_head  # noqa: E402
from eval_interior_direction import m1_direction  # noqa: E402

LWR, RWR = 9, 10

MAX_D = 3.0  # export pairs up to 3 body heights apart: well beyond the 1.3 interaction rule, keeps the file small


def speeds(ts, fx, fy, bh):
    v = np.zeros(len(ts))
    for k in range(len(ts)):
        w = np.where(np.abs(ts - ts[k]) <= 0.5)[0]
        dt = ts[w[-1]] - ts[w[0]]
        if dt > 0:
            v[k] = np.hypot(fx[w[-1]] - fx[w[0]], fy[w[-1]] - fy[w[0]]) / dt / np.median(bh[w])
    return v


def centre(P, k):
    kp = P["kp"][k]
    if kp[5, 2] > KP_VIS and kp[6, 2] > KP_VIS:
        return (kp[5, :2] + kp[6, :2]) / 2
    return np.array([P["fx"][k], P["fy"][k] - 0.6 * P["bh"][k]])


def angle(A, ka, B, kb):
    d = A["dir"][ka]
    if d is None:
        return None
    v = centre(B, kb) - centre(A, ka)
    n = np.linalg.norm(v)
    if n < 1e-6:
        return 0
    return int(round(np.degrees(np.arccos(np.clip(np.dot(d, v / n), -1, 1)))))


def wrist(A, ka, B, kb):
    wa = [A["kp"][ka][j, :2] for j in (LWR, RWR) if A["kp"][ka][j, 2] > KP_VIS]
    wb = [B["kp"][kb][j, :2] for j in (LWR, RWR) if B["kp"][kb][j, 2] > KP_VIS]
    if not wa or not wb:
        return None
    dmin = min(np.hypot(*(p - q)) for p in wa for q in wb)
    return round(float(dmin / ((A["bh"][ka] + B["bh"][kb]) / 2)), 3)


def kp_draw(P, k):
    c, d = centre(P, k), P["dir"][k]
    kp = P["kp"][k]
    return {"c": [round(float(c[0])), round(float(c[1]))],
            "dir": None if d is None else [round(float(d[0]), 3), round(float(d[1]), 3)],
            "wr": [[round(float(kp[j, 0])), round(float(kp[j, 1]))] for j in (LWR, RWR) if kp[j, 2] > KP_VIS],
            "bh": round(float(P["bh"][k]))}


def main():
    ap = argparse.ArgumentParser()
    for k in ("tracks", "staff", "thumbs", "video", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "thumbs").mkdir(parents=True, exist_ok=True)
    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    staff = sorted(int(t) for t, v in json.loads(Path(a.staff).read_text())["per_track"].items() if v["pred"] == "staff")

    per = {}
    for t in np.unique(rows[:, 1]).astype(int):
        ii = np.where(rows[:, 1] == t)[0]
        ii = ii[np.argsort(rows[ii, 0])]
        ts = rows[ii, 0] / a.fps
        fx, fy = (rows[ii, 2] + rows[ii, 4]) / 2, rows[ii, 5]
        bh = np.maximum(rows[ii, 5] - rows[ii, 3], 1)
        per[t] = {"f": rows[ii, 0].astype(int), "ts": ts, "fx": fx, "fy": fy, "bh": bh,
                  "v": speeds(ts, fx, fy, bh), "h": np.array([rule_head(kpts[i]) for i in ii]),
                  "kp": kpts[ii], "dir": [m1_direction(kpts[i]) for i in ii]}

    staff_meta, pairs = [], []
    for s in staff:
        S = per[s]
        staff_meta.append({"track_id": s, "t0": round(float(S["ts"][0]), 2), "t1": round(float(S["ts"][-1]), 2),
                           "p0": [round(float(S["fx"][0])), round(float(S["fy"][0]))],
                           "p1": [round(float(S["fx"][-1])), round(float(S["fy"][-1]))],
                           "h0": round(float(S["bh"][0])), "h1": round(float(S["bh"][-1]))})
        fi = {f: k for k, f in enumerate(S["f"])}
        for c, C in per.items():
            if c in staff:
                continue
            common = [(fi[f], k) for k, f in enumerate(C["f"]) if f in fi]
            if not common:
                continue
            ks, kc = np.array(common).T
            dist = np.hypot(S["fx"][ks] - C["fx"][kc], S["fy"][ks] - C["fy"][kc]) / ((S["bh"][ks] + C["bh"][kc]) / 2)
            if dist.min() > MAX_D:
                continue
            kmin = int(np.argmin(dist))
            fmin = int(S["f"][ks[kmin]])
            box = lambda T, k: [round(float(x)) for x in rows[np.where((rows[:, 1] == T) & (rows[:, 0] == fmin))[0][0], 2:6]]
            snap = {"frame": fmin, "t": round(fmin / a.fps, 2), "sbox": box(s, 0), "cbox": box(c, 0), "file": f"snap_{s:04d}_{c:04d}.jpg"}
            seq = [[round(float(S["ts"][a_]), 2), round(float(dd), 3), round(float(S["v"][a_]), 3), round(float(C["v"][b_]), 3),
                    int(S["h"][a_]), int(C["h"][b_]), angle(S, a_, C, b_), angle(C, b_, S, a_), wrist(S, a_, C, b_)]
                   for a_, b_, dd in zip(ks, kc, dist)]
            snap["skp"] = kp_draw(S, ks[kmin])
            snap["ckp"] = kp_draw(C, kc[kmin])
            pairs.append({"staff": s, "cust": int(c), "seq": seq, "snap": snap})
    for t in set(staff) | {p["cust"] for p in pairs}:
        src = Path(a.thumbs) / f"T{t:04d}.jpg"
        if src.exists():
            shutil.copy(src, out / "thumbs" / src.name)
    (out / "snaps").mkdir(exist_ok=True)
    want = {}
    for p in pairs:
        want.setdefault(p["snap"]["frame"], []).append(p)
    cap = cv2.VideoCapture(a.video)
    W = int(cap.get(3))
    fi, img = -1, None
    for f in sorted(want):
        while fi < f:
            ok, img = cap.read()
            fi += 1
        for p in want[f]:
            cv2.imwrite(str(out / "snaps" / p["snap"]["file"]), cv2.resize(img, (W // 2, img.shape[0] // 2)),
                        [cv2.IMWRITE_JPEG_QUALITY, 82])
    meta = {"snap_scale": 0.5, "stride_s": 0.1, "max_d_cap": MAX_D, "staff": staff_meta, "pairs": pairs}
    (out / "features.js").write_text("window.T3 = " + json.dumps(meta, separators=(",", ":")) + ";")
    print(len(staff), "staff tracks |", len(pairs), "staff-customer pairs within", MAX_D, "body heights")


if __name__ == "__main__":
    main()
