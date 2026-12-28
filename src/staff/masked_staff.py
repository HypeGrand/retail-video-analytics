"""Staff retrieval with the background removed (person silhouette only).

Why: square head / upper-body crops also contain the scene. A customer at
the cashier desk (#20) matched staff crops taken at the same desk because the
desk filled most of the crop. Here every crop (DB and query) keeps only the
pixels of that person's YOLO11-seg instance mask; everything else is set to
grey (128). Fully automatic and online (one seg pass per used frame).

Steps
  1. Rebuild the DB embeddings: same 871 staff detections (frames/boxes from
     the existing DINOv2 DB), masked crops, same DINOv2-small.
  2. Score the YOLO11m-pose tracks exactly like score_tracks.py (up to 16
     detections per track, leave-one-track-out via IoU mapping to old IDs),
     but on masked crops.
Mask choice: the seg instance whose box has the highest IoU with the
person's tracking box (>= 0.3); if none, the crop is skipped.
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
from score_tracks import iou  # noqa: E402

K = 16


def main():
    ap = argparse.ArgumentParser()
    for k in ("db", "old_tracks", "new_tracks", "labels", "video", "zones", "seg", "weights", "thresholds", "out"):
        ap.add_argument("--" + k.replace("_", "-"), dest=k, required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    a = ap.parse_args()
    from ultralytics import YOLO
    seg = YOLO(a.seg)
    out = Path(a.out)
    (out / "thumbs").mkdir(parents=True, exist_ok=True)
    (out / "examples").mkdir(exist_ok=True)

    db = np.load(a.db)
    old = np.load(a.old_tracks)["rows"]
    old_box = {(int(r[0]), int(r[1])): r[2:6] for r in old}
    d = np.load(a.new_tracks)
    rows, kpts = d["rows"], d["kpts"]

    # ---- jobs: (frame, person_box, part_box, kind, key)
    jobs = defaultdict(list)
    for part in ("head", "body"):
        for j, (f, t, b) in enumerate(zip(db[f"{part}_frame"], db[f"{part}_track"], db[f"{part}_box"])):
            pb = old_box.get((int(f), int(t)))
            if pb is not None:
                jobs[int(f)].append((pb, b, "db", (part, j)))
    all_t = [int(t) for t in np.unique(rows[:, 1])]
    cap = cv2.VideoCapture(a.video)
    W, H = int(cap.get(3)), int(cap.get(4))
    for t in all_t:
        ii = np.where(rows[:, 1] == t)[0]
        for i in ii[np.linspace(0, len(ii) - 1, min(K, len(ii))).astype(int)]:
            for part, b in (("head", head_box(rows[i, 2:6], kpts[i], W, H)), ("body", upper_body_box(kpts[i], W, H))):
                if b is not None:
                    jobs[int(rows[i, 0])].append((rows[i, 2:6], b, "q", (part, t)))
    print("frames to segment:", len(jobs), flush=True)

    crops = {"db": {"head": {}, "body": {}}, "q": {"head": defaultdict(list), "body": defaultdict(list)}}
    fi, img, n, ex = -1, None, 0, 0
    for f in sorted(jobs):
        while fi < f:
            ok, img = cap.read()
            fi += 1
        r = seg.predict(img, imgsz=a.imgsz, classes=[0], conf=0.25, verbose=False)[0]
        masks = []
        if r.masks is not None:
            for poly, bx in zip(r.masks.xy, r.boxes.xyxy.cpu().numpy()):
                m = np.zeros((H, W), np.uint8)
                if len(poly):
                    cv2.fillPoly(m, [poly.astype(np.int32)], 1)
                masks.append((bx, m))
        for pb, b, kind, key in jobs[f]:
            best, bi = None, 0.3
            for bx, m in masks:
                v = iou(pb, bx)
                if v >= bi:
                    best, bi = m, v
            if best is None:
                continue
            x1, y1, x2, y2 = [int(v) for v in b]
            c = img[y1:y2, x1:x2].copy()
            mm = best[y1:y2, x1:x2].astype(bool)
            if c.size == 0 or mm.mean() < 0.05:
                continue
            c[~mm] = 128
            rgb = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
            part, idx = key
            if kind == "db":
                crops["db"][part][idx] = rgb
            else:
                crops["q"][part][idx].append(rgb)
                if idx == 20 and ex < 6:
                    cv2.imwrite(str(out / "examples" / f"T0020_{part}_{ex}.jpg"), c)
                    ex += 1
        n += 1
        if n % 200 == 0:
            print(f"segmented {n}/{len(jobs)}", flush=True)

    emb = make("dinov2", a.weights)
    newdb = {}
    for part in ("head", "body"):
        idx = sorted(crops["db"][part])
        newdb[f"{part}_emb"] = emb([crops["db"][part][j] for j in idx])
        newdb[f"{part}_track"] = db[f"{part}_track"][idx]
    np.savez(out / "staff_db_masked.npz", **newdb)
    print("DB masked:", {p: len(newdb[f"{p}_track"]) for p in ("head", "body")}, flush=True)

    # leave-one-track-out mapping new -> old ids (same as score_tracks)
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
    mapping = {t: dict(c) for t, c in hits.items()}
    lab_old = {int(r["track_id"]): r["label"] for r in csv.DictReader(open(a.labels, newline=""))}

    def label_of(t):
        c = Counter()
        for o, k in mapping.get(t, {}).items():
            if lab_old.get(o) in ("staff", "customer"):
                c[lab_old[o]] += k
        return c.most_common(1)[0][0] if c else "unlabeled"

    score = {"head": {}, "body": {}}
    for part in ("head", "body"):
        R, rt = newdb[f"{part}_emb"], newdb[f"{part}_track"]
        for t, cl in crops["q"][part].items():
            Q = emb(cl)
            S = Q @ R.T
            S[:, np.isin(rt, list(mapping.get(t, {}).keys()))] = -1.0
            score[part][t] = round(float(S.max(1).mean()), 4)

    z = json.loads(Path(a.zones).read_text())["entrance"]["E_STORE"]
    store = [np.array(p, np.float32) for p in z]
    in_store = {t: any(any(cv2.pointPolygonTest(p, (float((r[2] + r[4]) / 2), float(r[5])), False) >= 0 for p in store)
                       for r in rows[rows[:, 1] == t]) for t in all_t}
    prev = {p["track_id"]: p for p in json.loads((Path("work/staff_m") / "scores.json").read_text())["people"]}
    people = [{"track_id": t, "label": label_of(t), "in_store": bool(in_store[t]),
               "head": score["head"].get(t), "body": score["body"].get(t),
               "head_before": prev.get(t, {}).get("head"), "body_before": prev.get(t, {}).get("body"),
               "old_ids": sorted(mapping.get(t, {}).keys()),
               "t_start": round(float(rows[rows[:, 1] == t][0, 0]) / 30, 1)} for t in all_t]
    for t in all_t:
        src = Path("work/staff_m/thumbs") / f"T{t:04d}.jpg"
        if src.exists():
            (out / "thumbs" / src.name).write_bytes(src.read_bytes())
    meta = {"model": "dinov2", "model_label": "dinov2-small · background removed (YOLO11-seg) · tracks yolo11m-pose", "people": people}
    (out / "scores.json").write_text(json.dumps(meta, indent=1))
    (out / "scores.js").write_text("window.STAFF = " + json.dumps(meta) + ";")

    def auc(part, key):
        P = [p for p in people if p["label"] in ("staff", "customer") and p[key] is not None]
        pos = np.array([p[key] for p in P if p["label"] == "staff"])
        neg = np.array([p[key] for p in P if p["label"] == "customer"])
        return round(float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()), 3)
    res = {"auc_head_before": auc("head", "head_before"), "auc_head_masked": auc("head", "head"),
           "auc_body_before": auc("body", "body_before"), "auc_body_masked": auc("body", "body")}
    p20 = next(p for p in people if p["track_id"] == 20)
    res["track20"] = {k: p20[k] for k in ("head_before", "head", "body_before", "body")}
    (out / "compare.json").write_text(json.dumps(res, indent=1))
    print(res)


if __name__ == "__main__":
    main()
