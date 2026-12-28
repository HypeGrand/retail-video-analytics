"""Ablation of CLIP text-prompt staff detection (Task 3).

Each fix is scored on its own and combined. All rules were fixed before
scoring, and labels are used ONLY for scoring.
  seg     : YOLO11s-seg mask for the person (matched to the track box by
            IoU >= 0.3); pixels outside the mask are set to grey 128 before
            CLIP. With no matching mask, the unmasked crop is used.
  quality : a crop is kept only if both shoulders are visible (kp conf >
            0.3) and the box is at least 60 px tall. A track with no
            passing crop falls back to all its crops.
  store   : a track can be staff only if at least one of its foot points
            (box bottom centre) lies inside an E_STORE polygon.
Prompts, K = 8 crops per track and the 0.5 cut-off are unchanged from
eval_staff_zero_shot.py.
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
from eval_staff_zero_shot import K, PROMPTS  # noqa: E402

MIN_H = 60
IOU_MIN = 0.3


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--zones", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--seg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--examples", default=None, help="save masked example crops here")
    a = ap.parse_args()

    lab = {int(r["track_id"]): r["label"] for r in csv.DictReader(open(a.labels, newline=""))
           if r["label"] in ("staff", "customer")}
    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    store = [np.array(p, np.float32) for p in json.loads(Path(a.zones).read_text())["entrance"]["E_STORE"]]

    in_store = {}
    for t in lab:
        rr = rows[rows[:, 1] == t]
        in_store[t] = any(any(cv2.pointPolygonTest(p, (float((r[2] + r[4]) / 2), float(r[5])), False) >= 0
                              for p in store) for r in rr)

    want = {}
    for t in lab:
        ii = np.where(rows[:, 1] == t)[0]
        for i in ii[np.linspace(0, len(ii) - 1, min(K, len(ii))).astype(int)]:
            want.setdefault(int(rows[i, 0]), []).append(int(i))

    from ultralytics import YOLO
    seg = YOLO(a.seg)
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(a.clip).eval()
    proc = CLIPProcessor.from_pretrained(a.clip)

    recs = []
    raw_c, seg_c = [], []
    n_masked = 0
    cap = cv2.VideoCapture(a.video)
    H, W = int(cap.get(4)), int(cap.get(3))
    fi, img = -1, None
    saved = 0
    for f in sorted(want):
        while fi < f:
            ok, img = cap.read()
            fi += 1
        res = seg.predict(img, imgsz=960, classes=[0], conf=0.25, verbose=False)[0]
        sboxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
        polys = res.masks.xy if res.masks is not None else []
        for i in want[f]:
            t = int(rows[i, 1])
            b = rows[i, 2:6]
            x1, y1, x2, y2 = [int(v) for v in b]
            x1, y1 = max(0, x1), max(0, y1)
            if x2 <= x1 or y2 <= y1:
                continue
            crop = img[y1:y2, x1:x2]
            masked = crop
            if len(sboxes):
                j = int(np.argmax([iou(b, s) for s in sboxes]))
                if iou(b, sboxes[j]) >= IOU_MIN and len(polys[j]) >= 3:
                    m = np.zeros((H, W), np.uint8)
                    cv2.fillPoly(m, [polys[j].astype(np.int32)], 255)
                    full = img.copy()
                    full[m == 0] = 128
                    masked = full[y1:y2, x1:x2]
                    n_masked += 1
            k = kpts[i]
            good = bool(k[5, 2] > KP_VIS and k[6, 2] > KP_VIS and (y2 - y1) >= MIN_H)
            recs.append((t, good))
            raw_c.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            seg_c.append(cv2.cvtColor(masked, cv2.COLOR_BGR2RGB))
            if a.examples and saved < 400:
                Path(a.examples).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(Path(a.examples) / f"T{t:04d}_F{f:05d}_{lab[t]}.jpg"), np.hstack(
                    [cv2.resize(crop, (100, 200)), cv2.resize(masked, (100, 200))]))
                saved += 1

    def clip_p(imgs):
        out = []
        for s in range(0, len(imgs), 32):
            with torch.no_grad():
                inp = proc(text=PROMPTS, images=imgs[s:s + 32], return_tensors="pt", padding=True)
                out += model(**inp).logits_per_image.softmax(1)[:, 0].tolist()
        return np.array(out)

    p_raw, p_seg = clip_p(raw_c), clip_p(seg_c)
    tid = np.array([r[0] for r in recs])
    good = np.array([r[1] for r in recs])

    def track_score(p, use_quality):
        s = {}
        for t in lab:
            m = tid == t
            if use_quality and (m & good).any():
                m = m & good
            s[t] = float(p[m].mean()) if m.any() else 0.0
        return s

    tids = sorted(lab)
    y = np.array([lab[t] == "staff" for t in tids], int)
    variants = {
        "baseline (text)": (p_raw, False, False),
        "+ seg": (p_seg, False, False),
        "+ quality": (p_raw, True, False),
        "+ store": (p_raw, False, True),
        "+ seg + quality": (p_seg, True, False),
        "+ seg + quality + store": (p_seg, True, True),
    }
    rep = {"n_crops": len(recs), "n_masked": n_masked, "n_quality_ok": int(good.sum()),
           "staff_tracks_never_in_store": [t for t in tids if lab[t] == "staff" and not in_store[t]],
           "variants": {}, "per_track": {}}
    print(f"crops {len(recs)} masked {n_masked} quality-ok {int(good.sum())}")
    print(f"{'variant':26s} acc   bal   prec  rec   f1    tp fp fn")
    for name, (p, q, st) in variants.items():
        s = track_score(p, q)
        pred = np.array([(s[t] > 0.5) and (in_store[t] or not st) for t in tids], int)
        m = metrics(y, pred)
        rep["variants"][name] = m
        print(f"{name:26s} {m['accuracy']:.2f}  {m['balanced_acc']:.2f}  {m['precision']:.2f}  {m['recall']:.2f}  "
              f"{m['f1']:.2f}  {m['tp']:2d} {m['fp']:2d} {m['fn']:2d}")
        if name == "+ seg + quality + store":
            rep["per_track"] = {int(t): {"label": lab[t], "score": round(s[t], 3), "in_store": bool(in_store[t]),
                                         "pred": "staff" if pr else "customer"} for t, pr in zip(tids, pred)}
    print("staff never in E_STORE:", rep["staff_tracks_never_in_store"])
    Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
