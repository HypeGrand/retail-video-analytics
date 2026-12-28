"""CLIP zero-shot staff detection on TORSO-ONLY crops (Task 3).

Torso box = bounding box of shoulders (5, 6) and hips (11, 12), padded by
15% of its width. A crop needs both shoulders and at least one hip with
conf > KP_VIS, and is at least 24 px tall; otherwise it is skipped. When
only one hip is visible, the box still spans down to that hip. Up to K
detections per track are tried, evenly spread over time. Track score =
mean P(staff) over its valid torso crops; staff if > 0.5. A track with no
valid crop is predicted customer. All rules were fixed before scoring.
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

K = 16
PROMPTS = ["a person's torso wearing a black apron",
           "a person's torso wearing casual clothes"]


def torso_box(kp, W, H):
    if kp[5, 2] <= KP_VIS or kp[6, 2] <= KP_VIS:
        return None
    hips = [j for j in (11, 12) if kp[j, 2] > KP_VIS]
    if not hips:
        return None
    pts = kp[[5, 6] + hips, :2]
    x1, y1 = pts.min(0)
    x2, y2 = pts.max(0)
    pad = 0.15 * max(x2 - x1, 1)
    x1, x2 = max(0, x1 - pad), min(W, x2 + pad)
    y1, y2 = max(0, y1 - pad * 0.5), min(H, y2 + pad * 0.5)
    if y2 - y1 < 24 or x2 - x1 < 12:
        return None
    return int(x1), int(y1), int(x2), int(y2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--crops-dir", default=None, help="save example torso crops")
    a = ap.parse_args()

    lab = {int(r["track_id"]): r["label"] for r in csv.DictReader(open(a.labels, newline=""))
           if r["label"] in ("staff", "customer")}
    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    want = {}
    for t in lab:
        ii = np.where(rows[:, 1] == t)[0]
        for i in ii[np.linspace(0, len(ii) - 1, min(K, len(ii))).astype(int)]:
            want.setdefault(int(rows[i, 0]), []).append(int(i))

    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(a.clip).eval()
    proc = CLIPProcessor.from_pretrained(a.clip)
    p_staff, example = {}, {}
    cap = cv2.VideoCapture(a.video)
    W, H = int(cap.get(3)), int(cap.get(4))
    fi, img = -1, None
    for f in sorted(want):
        while fi < f:
            ok, img = cap.read()
            fi += 1
        crops, tids = [], []
        for i in want[f]:
            b = torso_box(kpts[i], W, H)
            if b is None:
                continue
            x1, y1, x2, y2 = b
            c = img[y1:y2, x1:x2]
            crops.append(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
            tids.append(int(rows[i, 1]))
            if int(rows[i, 1]) not in example or c.shape[0] > example[int(rows[i, 1])].shape[0]:
                example[int(rows[i, 1])] = c
        if crops:
            with torch.no_grad():
                inp = proc(text=PROMPTS, images=crops, return_tensors="pt", padding=True)
                pr = model(**inp).logits_per_image.softmax(1)[:, 0].tolist()
            for t, p in zip(tids, pr):
                p_staff.setdefault(t, []).append(p)

    tids = sorted(lab)
    y = np.array([lab[t] == "staff" for t in tids], int)
    s = np.array([np.mean(p_staff[t]) if t in p_staff else 0.0 for t in tids])
    pred = (s > 0.5).astype(int)
    cov = {"staff": int(sum(1 for t in tids if lab[t] == "staff" and t in p_staff)),
           "customer": int(sum(1 for t in tids if lab[t] == "customer" and t in p_staff))}
    rep = {"prompts": PROMPTS, "k_per_track": K, "tracks_with_torso_crop": cov,
           "model": metrics(y, pred),
           "per_track": {int(t): {"label": lab[t], "clip_torso": round(float(v), 3),
                                  "n_crops": len(p_staff.get(t, []))} for t, v in zip(tids, s)}}
    Path(a.out).write_text(json.dumps(rep, indent=1))
    if a.crops_dir:
        Path(a.crops_dir).mkdir(parents=True, exist_ok=True)
        for t, c in example.items():
            cv2.imwrite(str(Path(a.crops_dir) / f"T{t:04d}_{lab[t]}.jpg"), c)
    m = rep["model"]
    print("coverage", cov, "of staff", int(y.sum()), "customer", int(len(y) - y.sum()))
    print(f"CLIP torso: acc {m['accuracy']:.2f} bal {m['balanced_acc']:.2f} prec {m['precision']:.2f} "
          f"rec {m['recall']:.2f} f1 {m['f1']:.2f} tp {m['tp']} fp {m['fp']} fn {m['fn']}")
    for g in ("staff", "customer"):
        v = np.array([x for t, x in zip(tids, s) if lab[t] == g and t in p_staff])
        print(g, "median %.2f min %.2f max %.2f" % (np.median(v), v.min(), v.max()))


if __name__ == "__main__":
    main()
