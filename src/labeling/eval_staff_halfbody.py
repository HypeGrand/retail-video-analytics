"""CLIP text staff detection, judged only on crops showing at least half a
body (rule: "head only cannot decide; at least half a body").

Half body = both shoulders (kp 5, 6) AND at least one hip (kp 11, 12)
visible with conf > KP_VIS, i.e. shoulders to waist are in view.
Full body = half body plus at least one ankle (kp 15, 16) visible.
Up to K = 16 detections per track are tried, evenly spread over time;
CLIP text P(staff) (same prompts) is averaged over the qualifying crops.
A track with no qualifying crop is UNDETERMINED and is not counted as staff.
Optional store rule: staff only if a foot point lies inside E_STORE.
Labels are used ONLY for scoring.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from compare_orientation import KP_VIS, metrics  # noqa: E402
from eval_staff_zero_shot import PROMPTS  # noqa: E402

K = 16


def body_level(k):
    half = k[5, 2] > KP_VIS and k[6, 2] > KP_VIS and (k[11, 2] > KP_VIS or k[12, 2] > KP_VIS)
    if not half:
        return 0
    return 2 if (k[15, 2] > KP_VIS or k[16, 2] > KP_VIS) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--zones", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    lab = {int(r["track_id"]): r["label"] for r in csv.DictReader(open(a.labels, newline=""))}
    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    store = [np.array(p, np.float32) for p in json.loads(Path(a.zones).read_text())["entrance"]["E_STORE"]]
    all_t = sorted(int(t) for t in np.unique(rows[:, 1]))
    in_store = {t: any(any(cv2.pointPolygonTest(p, (float((r[2] + r[4]) / 2), float(r[5])), False) >= 0
                           for p in store) for r in rows[rows[:, 1] == t]) for t in all_t}

    want = {}
    for t in all_t:
        ii = [i for i in np.where(rows[:, 1] == t)[0] if body_level(kpts[i]) >= 1]
        if not ii:
            continue
        ii = np.array(ii)
        for i in ii[np.linspace(0, len(ii) - 1, min(K, len(ii))).astype(int)]:
            want.setdefault(int(rows[i, 0]), []).append(int(i))

    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(a.clip).eval()
    proc = CLIPProcessor.from_pretrained(a.clip)
    p_staff = {}
    cap = cv2.VideoCapture(a.video)
    fi, img = -1, None
    for f in sorted(want):
        while fi < f:
            ok, img = cap.read()
            fi += 1
        crops, tids = [], []
        for i in want[f]:
            x1, y1, x2, y2 = rows[i, 2:6].astype(int)
            c = img[max(0, y1):y2, max(0, x1):x2]
            if c.size:
                crops.append(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)); tids.append(int(rows[i, 1]))
        if crops:
            with torch.no_grad():
                pr = model(**proc(text=PROMPTS, images=crops, return_tensors="pt", padding=True)
                           ).logits_per_image.softmax(1)[:, 0].tolist()
            for t, p in zip(tids, pr):
                p_staff.setdefault(t, []).append(p)

    per = {}
    for t in all_t:
        if t in p_staff:
            s = float(np.mean(p_staff[t]))
            st = s > 0.5
            per[t] = {"label": lab.get(t, "unlabeled"), "score": round(s, 3), "n_crops": len(p_staff[t]),
                      "in_store": bool(in_store[t]),
                      "pred": "staff" if st and in_store[t] else "customer",
                      "pred_no_store": "staff" if st else "customer"}
        else:
            per[t] = {"label": lab.get(t, "unlabeled"), "score": None, "n_crops": 0,
                      "in_store": bool(in_store[t]), "pred": "undetermined", "pred_no_store": "undetermined"}

    ev = [t for t in all_t if lab.get(t) in ("staff", "customer")]
    y = np.array([lab[t] == "staff" for t in ev], int)
    rep = {"rule": "half body = both shoulders + >=1 hip visible", "k_per_track": K, "variants": {}}
    print(f"{'variant':30s} acc   bal   prec  rec   f1    tp fp fn")
    for name, key in (("half-body", "pred_no_store"), ("half-body + store", "pred")):
        pred = np.array([per[t][key] == "staff" for t in ev], int)
        m = metrics(y, pred)
        rep["variants"][name] = m
        print(f"{name:30s} {m['accuracy']:.2f}  {m['balanced_acc']:.2f}  {m['precision']:.2f}  {m['recall']:.2f}  "
              f"{m['f1']:.2f}  {m['tp']:2d} {m['fp']:2d} {m['fn']:2d}")
    und = [t for t in ev if per[t]["pred"] == "undetermined"]
    rep["undetermined"] = {"staff": [t for t in und if lab[t] == "staff"],
                           "customer": [t for t in und if lab[t] == "customer"]}
    print("undetermined staff:", rep["undetermined"]["staff"], "| undetermined customers:",
          len(rep["undetermined"]["customer"]))
    rep["per_track"] = per
    Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
