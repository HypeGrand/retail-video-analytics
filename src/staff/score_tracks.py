"""Score a (new) tracking run against an existing staff embedding DB.

Used after switching the pose model (yolo11s -> yolo11m): the DB of staff
crops stays the same (crops are images, independent of track IDs), but the
track IDs change. This script:
  1. maps every new track to the old tracks it overlaps (box IoU >= 0.5 in
     the same frame), so old labels can score the new run and so a person's
     own DB entries can be left out (leave-one-track-out);
  2. cuts head and upper-body crops (same rules as staff_db.py) for up to K
     detections per new track and embeds them with the same model;
  3. head/body score = mean over crops of the max cosine similarity to DB
     entries that do NOT belong to the old tracks this new track overlaps;
  4. writes scores.json / scores.js / thumbs in the format the threshold
     explorer reads, plus pred_user.json using configs/staff_thresholds.json.
Labels are used only for scoring.
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling"))
from eval_staff_head_body import head_box  # noqa: E402
from staff_db import upper_body_box  # noqa: E402
from embedders import make  # noqa: E402

K = 16


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    for k in ("db", "old_tracks", "new_tracks", "labels", "video", "zones", "model", "weights", "thresholds", "out"):
        ap.add_argument("--" + k.replace("_", "-"), dest=k, required=True)
    # Gallery enrichment (step note): add these new-track IDs'
    # own crops to the staff gallery, and these as known-customer examples.
    # In-sample by design; leave-one-out does NOT apply to them.
    ap.add_argument("--add-staff", default="")
    ap.add_argument("--add-neg", default="")
    # Tracks left out of the evaluation (label "unclear"), decision:
    # #20's box merges the staff member and a customer at the desk, so it has
    # no single true label.
    ap.add_argument("--ignore", default="")
    # interior.mp4 (Task 2): everyone is inside the store, so the E_STORE rule
    # is off, and no leave-one-out masking applies (the DB holds entrance-camera
    # crops; interior track IDs are a different numbering).
    ap.add_argument("--region", default="entrance", choices=["entrance", "interior"])
    # write the final gallery (curated DB + added staff crops + customer examples)
    # as one file, so the pipeline does not depend on this run's track IDs
    ap.add_argument("--save-gallery", default="")
    a = ap.parse_args()
    add_s = {int(x) for x in a.add_staff.split(",") if x}
    add_n = {int(x) for x in a.add_neg.split(",") if x}
    ignore = {int(x) for x in a.ignore.split(",") if x}
    out = Path(a.out)
    (out / "thumbs").mkdir(parents=True, exist_ok=True)

    old = np.load(a.old_tracks)["rows"]
    d = np.load(a.new_tracks)
    rows, kpts = d["rows"], d["kpts"]
    old_by_f = defaultdict(list)
    for r in old:
        old_by_f[int(r[0])].append(r)
    hits = defaultdict(Counter)
    for r in rows:
        best, bi = None, 0.5
        for o in old_by_f.get(int(r[0]), []):
            v = iou(r[2:6], o[2:6])
            if v >= bi:
                best, bi = int(o[1]), v
        if best is not None:
            hits[int(r[1])][best] += 1
    mapping = {t: dict(c) for t, c in hits.items()} if a.region == "entrance" else {}

    lab_old = {int(r["track_id"]): r["label"] for r in csv.DictReader(open(a.labels, newline=""))}

    def label_of(t):
        if t in ignore:
            return "unclear"
        c = Counter()
        for o, n in mapping.get(t, {}).items():
            if lab_old.get(o) in ("staff", "customer"):
                c[lab_old[o]] += n
        return c.most_common(1)[0][0] if c else "unlabeled"

    z = json.loads(Path(a.zones).read_text())["entrance"]["E_STORE"]
    store = [np.array(p, np.float32) for p in z]
    all_t = [int(t) for t in np.unique(rows[:, 1])]
    in_store = {t: a.region == "interior" or any(any(cv2.pointPolygonTest(p, (float((r[2] + r[4]) / 2), float(r[5])), False) >= 0
                                                    for p in store) for r in rows[rows[:, 1] == t]) for t in all_t}

    want, thumb_of = {}, {}
    for t in all_t:
        ii = np.where(rows[:, 1] == t)[0]
        thumb_of[t] = int(ii[np.argmax(rows[ii, 5] - rows[ii, 3])])
        for i in ii[np.linspace(0, len(ii) - 1, min(K, len(ii))).astype(int)]:
            want.setdefault(int(rows[i, 0]), []).append(("q", int(i)))
        want.setdefault(int(rows[thumb_of[t], 0]), []).append(("thumb", thumb_of[t]))
    C = {"head": [], "body": []}
    M = {"head": [], "body": []}
    cap = cv2.VideoCapture(a.video)
    W, H = int(cap.get(3)), int(cap.get(4))
    fi, img = -1, None
    for f in sorted(want):
        while fi < f:
            ok, img = cap.read()
            fi += 1
        for kind, i in want[f]:
            t = int(rows[i, 1])
            if kind == "thumb":
                x1, y1, x2, y2 = rows[i, 2:6].astype(int)
                c = img[max(0, y1):y2, max(0, x1):x2]
                if c.size:
                    cv2.imwrite(str(out / "thumbs" / f"T{t:04d}.jpg"), cv2.resize(c, (max(1, int(160 * c.shape[1] / c.shape[0])), 160)))
                continue
            for part, b in (("head", head_box(rows[i, 2:6], kpts[i], W, H)), ("body", upper_body_box(kpts[i], W, H))):
                if b is not None:
                    C[part].append(cv2.cvtColor(img[b[1]:b[3], b[0]:b[2]], cv2.COLOR_BGR2RGB))
                    M[part].append(t)

    db = np.load(a.db)
    emb = make(a.model, a.weights)
    score = {"head": {}, "body": {}}
    negs = {"head": {}, "body": {}}
    gal = {}
    for part in ("head", "body"):
        R, rt = db[f"{part}_emb"], db[f"{part}_track"]
        Q, qt = emb(C[part]), np.array(M[part])
        ks = np.isin(qt, list(add_s))
        R, rt = np.vstack([R, Q[ks]]), np.concatenate([rt, 10**6 + qt[ks]])  # offset: never masked
        kn = np.isin(qt, list(add_n))
        gal[f"{part}_staff"], gal[f"{part}_neg"] = R.astype(np.float32), Q[kn].astype(np.float32)
        if kn.any():
            NS = Q @ Q[kn].T
            for t in np.unique(qt):
                negs[part][int(t)] = round(float(NS[qt == t].max(1).mean()), 4)
        S = Q @ R.T
        for t in np.unique(qt):
            own = set(mapping.get(int(t), {}).keys())
            mask = np.isin(rt, list(own))
            St = S[qt == t].copy()
            St[:, mask] = -1.0
            score[part][int(t)] = round(float(St.max(1).mean()), 4)

    if a.save_gallery:
        np.savez(a.save_gallery, **gal)
        print("gallery saved:", {k: v.shape for k, v in gal.items()})
    th = json.loads(Path(a.thresholds).read_text())
    tt = th[a.model]

    def pred(t):
        h, b = score["head"].get(t), score["body"].get(t)
        oh = None if h is None else h >= tt["head"]
        ob = None if b is None else b >= tt["body"]
        r = (oh and ob) if (oh is not None and ob is not None) else (oh if oh is not None else (ob or False))
        # veto: closer to a known customer than to any staff crop
        for part, v in (("head", h), ("body", b)):
            n = negs[part].get(t)
            if v is not None and n is not None and n >= v:
                r = False
        return bool(r) and in_store[t]

    people = [{"track_id": t, "label": label_of(t), "in_store": bool(in_store[t]), "head": score["head"].get(t),
               "body": score["body"].get(t), "neg_head": negs["head"].get(t), "neg_body": negs["body"].get(t), "old_ids": sorted(mapping.get(t, {}).keys()),
               "t_start": round(float(rows[rows[:, 1] == t][0, 0]) / 30, 1)} for t in all_t]
    meta = {"model": a.model, "model_label": f"{a.model} · DB 871 deteksi · tracks yolo11m-pose", "people": people}
    (out / "scores.json").write_text(json.dumps(meta, indent=1))
    (out / "scores.js").write_text("window.STAFF = " + json.dumps(meta) + ";")
    (out / "pred_user.json").write_text(json.dumps({"thresholds": tt, "per_track": {str(p["track_id"]): {
        "label": p["label"], "head": p["head"], "body": p["body"], "pred": "staff" if pred(p["track_id"]) else "customer"}
        for p in people}}, indent=1))
    L = [p for p in people if p["label"] in ("staff", "customer")]
    tp = sum(pred(p["track_id"]) and p["label"] == "staff" for p in L)
    fp = sum(pred(p["track_id"]) and p["label"] == "customer" for p in L)
    ns = sum(p["label"] == "staff" for p in L)
    print(f"tracks {len(all_t)} | labelled {len(L)} (staff {ns}) | at chosen thresholds: TP {tp} FN {ns - tp} FP {fp} "
          f"| precision {tp / max(tp + fp, 1):.2f} recall {tp / max(ns, 1):.2f} | flagged {sum(pred(t) for t in all_t)}")


if __name__ == "__main__":
    main()
