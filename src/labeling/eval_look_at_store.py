"""Entrance: which zero-shot rule best says "head toward the store"?

Labels (orientation_labels.csv, head_label) are used ONLY for scoring.
No rule parameter is tuned on them: each rule is scored threshold-free
(AUC of a continuous score) and at one a-priori cut fixed below.

Rules
  M1_face   : nose + both eyes visible (rule_head). Binary. This is "face
              visible to the camera".
  WH_cam    : WHENet |yaw| < 90 (head faces the camera). Score = -|yaw|.
  WH_store  : WHENet head direction in the image vs the direction from the
              head to the nearest point of E_STORE. Score = cos(angle);
              a-priori cut: angle < 90 deg (head points into the store's
              half-plane).
  M1_store  : the same, with the M1 shoulder-normal direction instead of
              WHENet.
  WH_turn   : WH_store but only counted when the head is turned away from
              the walking direction (angle(head, walk) >= 45 deg, a-priori)
              — i.e. looking at the store rather than just walking at it.
              Score = cos(head, store) if turned else -1.
  DM_cam / DM_store : the same as WH_cam / WH_store with DMHead
              (PINTO0309, dmhead_nomask: 6DRepNet/SynergyNet front + WHENet
              rear, full-range yaw; same input/output format as WHENet).
  M1_headdir: pure head keypoints: nose minus centre of visible ears (else
              eyes) vs direction to E_STORE; cut angle < 90.
Subsets: all samples, and samples where the person walks toward the camera
(foot moving down the image), where M1_face is suspected to over-fire.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from compare_orientation import metrics, rule_head  # noqa: E402
from eval_interior_direction import head_centre, m1_direction, whenet_direction, whenet_yaws  # noqa: E402


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return None
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def nearest_on_poly(p, polys):
    best, bd = None, 1e18
    for q in polys:
        for a, b in zip(q, np.roll(q, -1, axis=0)):
            ab = b - a
            t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
            c = a + t * ab
            d = np.hypot(*(p - c))
            if d < bd:
                best, bd = c, d
    return best


def ang(u, v):
    if u is None or v is None:
        return None
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-6 or nv < 1e-6:
        return None
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / nu / nv, -1, 1))))


def main():
    ap = argparse.ArgumentParser()
    for k in ("labels", "samples", "tracks", "heads", "zones", "whenet", "dmhead", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()

    lab = {r["sample_id"]: r for r in csv.DictReader(open(a.labels, newline=""))
           if r["head_label"] in ("toward_store", "not_toward_store") and not r["skip"]}
    smp = {r["sample_id"]: r for r in csv.DictReader(open(a.samples, newline=""))}
    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    idx = {(int(r[1]), int(r[0])): i for i, r in enumerate(rows)}
    store = [np.array(q, float) for q in json.loads(Path(a.zones).read_text())["entrance"]["E_STORE"]]
    yaws = whenet_yaws(a.whenet, a.heads, set(lab))
    dyaws = whenet_yaws(a.dmhead, a.heads, set(lab))

    recs = []
    for sid, L in lab.items():
        t, f = int(L["track_id"]), int(L["frame"])
        i = idx.get((t, f))
        if i is None:
            continue
        kp = kpts[i]
        tr = rows[rows[:, 1] == t]
        tr = tr[np.argsort(tr[:, 0])]
        near = tr[np.abs(tr[:, 0] - f) <= 15]  # +-0.5 s
        foot = lambda r: np.array([(r[2] + r[4]) / 2, r[5]])
        walk = foot(near[-1]) - foot(near[0]) if len(near) >= 2 else None
        if walk is not None and np.linalg.norm(walk) < 0.05 * (rows[i, 5] - rows[i, 3]):
            walk = None  # standing still
        hc = head_centre(rows[i], kp)
        to_store = nearest_on_poly(foot(rows[i]), store) - hc
        hw = whenet_direction(yaws[sid])
        hm = m1_direction(kp)
        hd = whenet_direction(dyaws[sid])
        a_ds = ang(hd, to_store)
        vis = lambda j: kp[j, 2] > 0.3
        back = [j for j in (3, 4) if vis(j)] or [j for j in (1, 2) if vis(j)]
        hk = (kp[0, :2] - kp[back, :2].mean(0)) if (vis(0) and back) else None
        a_hk = ang(hk, to_store)
        a_ws, a_ms = ang(hw, to_store), ang(hm, to_store)
        a_hw = ang(hw, walk)
        recs.append({
            "y": int(L["head_label"] == "toward_store"),
            "toward_cam": walk is not None and walk[1] > 0,
            "M1_face": float(rule_head(kp)),
            "WH_cam": -abs(yaws[sid]),
            "WH_store": np.cos(np.radians(a_ws)),
            "M1_store": -2.0 if a_ms is None else np.cos(np.radians(a_ms)),
            "DM_cam": -abs(dyaws[sid]),
            "DM_store": np.cos(np.radians(a_ds)),
            "M1_headdir": -2.0 if a_hk is None else np.cos(np.radians(a_hk)),
            "WH_turn": (np.cos(np.radians(a_ws)) if (a_hw is None or a_hw >= 45) else -1.0),
        })
    cuts = {"M1_face": 0.5, "M1_headdir": 0.0, "M1_store": 0.0, "WH_cam": -90.0, "WH_store": 0.0,
            "DM_cam": -90.0, "DM_store": 0.0, "WH_turn": 0.0}
    res = {}
    for subset, keep in (("all", lambda r: True), ("walking_toward_camera", lambda r: r["toward_cam"])):
        R = [r for r in recs if keep(r)]
        y = [r["y"] for r in R]
        res[subset] = {"n": len(R), "positives": int(sum(y))}
        for m, c in cuts.items():
            s = [r[m] for r in R]
            p = [int(v > c) for v in s]
            mm = metrics(np.array(y), np.array(p))
            res[subset][m] = {"auc": None if auc(y, s) is None else round(auc(y, s), 3),
                              **{k: round(float(v), 3) if isinstance(v, float) else int(v) for k, v in mm.items()}}
    Path(a.out).write_text(json.dumps({"rules": __doc__, "results": res}, indent=1))
    for subset, r in res.items():
        print(f"\n{subset}: n={r['n']} positives={r['positives']}")
        print(f"{'rule':10s} {'AUC':>6s} {'bal-acc':>8s} {'prec':>6s} {'rec':>6s} {'F1':>6s}")
        for m in cuts:
            x = r[m]
            print(f"{m:10s} {str(x['auc']):>6s} {x['balanced_acc']:8.2f} {x['precision']:6.2f} {x['recall']:6.2f} {x['f1']:6.2f}")


if __name__ == "__main__":
    main()
