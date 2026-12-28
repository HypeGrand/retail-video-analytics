"""Zero-shot staff detection per tracked person (Task 3), scored against
manual per-track labels (labels used ONLY for scoring).

Per track, up to K detections evenly spread over time are cropped. Rules,
all fixed before scoring:
  CLIP     : body crop vs two prompts; per-crop P(staff); track = staff if
             mean P(staff) > 0.5 (the natural 2-class boundary).
  dark     : torso polygon from keypoints (shoulders 5,6 + hips 11,12);
             fraction of pixels with HSV value < 64 (darkest quarter);
             track = staff if mean fraction > 0.5 (torso mostly dark,
             i.e. a black / navy apron).
  both     : CLIP AND dark.
  either   : CLIP OR dark.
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

K = 8
PROMPTS = ["a photo of a store employee wearing a black apron",
           "a photo of a shopper in casual clothes"]
DARK_V = 64


def torso_dark_fraction(img, kp):
    idx = [5, 6, 12, 11]
    if any(kp[j, 2] <= KP_VIS for j in idx):
        return None
    poly = kp[idx, :2].astype(np.int32)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    if mask.sum() < 255 * 30:
        return None
    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2][mask > 0]
    return float((v < DARK_V).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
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
    p_staff, dark = {}, {}
    cap = cv2.VideoCapture(a.video)
    fi, img = -1, None
    for f in sorted(want):
        while fi < f:
            ok, img = cap.read()
            fi += 1
        crops, tids = [], []
        for i in want[f]:
            t = int(rows[i, 1])
            x1, y1, x2, y2 = rows[i, 2:6].astype(int)
            c = img[max(0, y1):y2, max(0, x1):x2]
            if c.size == 0:
                continue
            crops.append(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
            tids.append(t)
            df = torso_dark_fraction(img, kpts[i])
            if df is not None:
                dark.setdefault(t, []).append(df)
        if crops:
            with torch.no_grad():
                inp = proc(text=PROMPTS, images=crops, return_tensors="pt", padding=True)
                pr = model(**inp).logits_per_image.softmax(1)[:, 0].tolist()
            for t, p in zip(tids, pr):
                p_staff.setdefault(t, []).append(p)

    tids = sorted(lab)
    y = np.array([lab[t] == "staff" for t in tids], int)
    clip_s = np.array([np.mean(p_staff.get(t, [0])) for t in tids])
    dark_s = np.array([np.mean(dark[t]) if t in dark else 0.0 for t in tids])
    preds = {"CLIP": (clip_s > 0.5).astype(int), "dark torso": (dark_s > 0.5).astype(int)}
    preds["both (AND)"] = preds["CLIP"] & preds["dark torso"]
    preds["either (OR)"] = preds["CLIP"] | preds["dark torso"]
    rep = {"n_tracks": len(tids), "n_staff": int(y.sum()), "prompts": PROMPTS,
           "dark_v": DARK_V, "k_per_track": K,
           "models": {k: metrics(y, p) for k, p in preds.items()},
           "per_track": {int(t): {"label": lab[t], "clip": round(float(c), 3), "dark": round(float(dk), 3)}
                         for t, c, dk in zip(tids, clip_s, dark_s)}}
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(f"tracks={len(tids)} staff={int(y.sum())}")
    print(f"{'method':12s} acc   bal   prec  rec   f1    tp fp fn")
    for k, m in rep["models"].items():
        print(f"{k:12s} {m['accuracy']:.2f}  {m['balanced_acc']:.2f}  {m['precision']:.2f}  "
              f"{m['recall']:.2f}  {m['f1']:.2f}  {m['tp']:2d} {m['fp']:2d} {m['fn']:2d}")


if __name__ == "__main__":
    main()
