"""Head + body retrieval for staff , Task 3.

Galleries: every staff crop I picked (references_user_all.json) is
split into a HEAD crop and a BODY crop using that detection's keypoints:
  head : box around the visible head keypoints (nose, eyes, ears 0-4),
         side = 0.6 x shoulder width (min 16 px); if no head keypoint is
         visible, the top 22% of the person box
  body : box around shoulders, hips, knees and ankles (5, 6, 11-16), padded
         10%; needs both shoulders and at least one hip, otherwise no body
Query side: up to K = 16 detections per track, split the same way.
  head score = mean over the track's head crops of the max cosine
               similarity (CLIP image embedding) to a head reference from a
               DIFFERENT track (leave-one-track-out)
  body score = the same, with body crops and body references
Cut-offs: Otsu split of all tracks' head scores and of all tracks' body
scores (no labels).
Decision: both available -> staff if head AND body pass; only one
available -> that one decides. Also scored with the E_STORE rule.
staff_labels.csv is used only for scoring. CLIP is a general image model,
not a face-recognition model, and no biometric template is built.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from compare_orientation import KP_VIS, metrics  # noqa: E402
from eval_staff_retrieval import embed  # noqa: E402
from eval_staff_retrieval_staffonly import auc, otsu  # noqa: E402

K = 16


def head_box(box, k, W, H):
    x1, y1, x2, y2 = box
    vis = [j for j in range(5) if k[j, 2] > KP_VIS]
    if vis:
        cx, cy = k[vis, 0].mean(), k[vis, 1].mean()
        sw = abs(k[5, 0] - k[6, 0]) if k[5, 2] > KP_VIS and k[6, 2] > KP_VIS else 0.25 * (x2 - x1)
        s = max(16.0, 0.6 * sw) if sw > 0 else max(16.0, 0.25 * (x2 - x1))
        b = (cx - s, cy - s, cx + s, cy + s)
    else:
        b = (x1, y1, x2, y1 + 0.22 * (y2 - y1))
    b = [int(max(0, b[0])), int(max(0, b[1])), int(min(W, b[2])), int(min(H, b[3]))]
    return b if b[2] - b[0] >= 8 and b[3] - b[1] >= 8 else None


def body_box(k, W, H):
    if not (k[5, 2] > KP_VIS and k[6, 2] > KP_VIS and (k[11, 2] > KP_VIS or k[12, 2] > KP_VIS)):
        return None
    idx = [j for j in (5, 6, 11, 12, 13, 14, 15, 16) if k[j, 2] > KP_VIS]
    p = k[idx, :2]
    x1, y1 = p.min(0)
    x2, y2 = p.max(0)
    px, py = 0.1 * (x2 - x1 + 1), 0.1 * (y2 - y1 + 1)
    b = [int(max(0, x1 - px)), int(max(0, y1 - py)), int(min(W, x2 + px)), int(min(H, y2 + py))]
    return b if b[2] - b[0] >= 12 and b[3] - b[1] >= 24 else None


def main():
    ap = argparse.ArgumentParser()
    for k in ("refs", "labels", "tracks", "video", "clip", "zones", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--sheet", default=None)
    a = ap.parse_args()

    refs = [r for r in json.loads(Path(a.refs).read_text())["refs"] if r["role"] == "staff"]
    lab = {int(r["track_id"]): r["label"] for r in csv.DictReader(open(a.labels, newline=""))}
    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    key = {(int(r[1]), int(r[0])): i for i, r in enumerate(rows)}
    all_t = [int(t) for t in np.unique(rows[:, 1])]
    store = [np.array(p, np.float32) for p in json.loads(Path(a.zones).read_text())["entrance"]["E_STORE"]]
    in_store = {t: any(any(cv2.pointPolygonTest(p, (float((r[2] + r[4]) / 2), float(r[5])), False) >= 0
                           for p in store) for r in rows[rows[:, 1] == t]) for t in all_t}

    want = {}
    for r in refs:
        i = key.get((r["track_id"], r["frame"]))
        if i is not None:
            want.setdefault(r["frame"], []).append(("ref", i))
    for t in all_t:
        ii = np.where(rows[:, 1] == t)[0]
        for i in ii[np.linspace(0, len(ii) - 1, min(K, len(ii))).astype(int)]:
            want.setdefault(int(rows[i, 0]), []).append(("trk", int(i)))

    G = {("ref", "head"): [], ("ref", "body"): [], ("trk", "head"): [], ("trk", "body"): []}
    T = {k: [] for k in G}
    cap = cv2.VideoCapture(a.video)
    W, H = int(cap.get(3)), int(cap.get(4))
    fi, img = -1, None
    for f in sorted(want):
        while fi < f:
            ok, img = cap.read()
            fi += 1
        for kind, i in want[f]:
            t = int(rows[i, 1])
            hb = head_box(rows[i, 2:6], kpts[i], W, H)
            bb = body_box(kpts[i], W, H)
            for part, b in (("head", hb), ("body", bb)):
                if b is not None:
                    G[(kind, part)].append(cv2.cvtColor(img[b[1]:b[3], b[0]:b[2]], cv2.COLOR_BGR2RGB))
                    T[(kind, part)].append(t)

    if a.sheet:
        rows_img = []
        for part in ("head", "body"):
            tiles = [cv2.resize(cv2.cvtColor(c, cv2.COLOR_RGB2BGR), (90, 90 if part == "head" else 150))
                     for c in G[("ref", part)][::max(1, len(G[("ref", part)]) // 20)][:20]]
            rows_img.append(np.hstack(tiles) if tiles else np.zeros((10, 10, 3), np.uint8))
        w = max(r.shape[1] for r in rows_img)
        cv2.imwrite(a.sheet, np.vstack([np.pad(r, ((0, 6), (0, w - r.shape[1]), (0, 0)), constant_values=255)
                                        for r in rows_img]))

    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(a.clip).eval()
    proc = CLIPProcessor.from_pretrained(a.clip)
    score = {"head": {}, "body": {}}
    for part in ("head", "body"):
        R = embed(model, proc, G[("ref", part)])
        Q = embed(model, proc, G[("trk", part)])
        rt, qt = np.array(T[("ref", part)]), np.array(T[("trk", part)])
        S = Q @ R.T
        S[qt[:, None] == rt[None, :]] = -1.0
        cs = S.max(1)
        for t in np.unique(qt):
            score[part][int(t)] = float(cs[qt == t].mean())
    cut = {p: otsu(np.array(list(score[p].values()))) for p in score}

    def decide(t):
        h, b = score["head"].get(t), score["body"].get(t)
        if h is None and b is None:
            return None
        ok_h = None if h is None else h >= cut["head"]
        ok_b = None if b is None else b >= cut["body"]
        if ok_h is not None and ok_b is not None:
            return ok_h and ok_b
        return ok_h if ok_h is not None else ok_b

    ev = [t for t in all_t if lab.get(t) in ("staff", "customer")]
    y = np.array([lab[t] == "staff" for t in ev], int)
    rep = {"n_refs": {p: len(G[("ref", p)]) for p in score}, "cutoffs": {p: round(v, 4) for p, v in cut.items()},
           "auc": {}, "variants": {}}
    for p in score:
        has = [t for t in ev if t in score[p]]
        rep["auc"][p] = auc(np.array([lab[t] == "staff" for t in has], int), np.array([score[p][t] for t in has]))
    print("refs", rep["n_refs"], "| Otsu cut-offs", rep["cutoffs"], "| AUC", {k: round(v, 3) for k, v in rep["auc"].items()})
    print(f"{'variant':26s} acc   bal   prec  rec   f1    tp fp fn")
    rules = {
        "head only": lambda t: score["head"].get(t, -1) >= cut["head"],
        "body only": lambda t: score["body"].get(t, -1) >= cut["body"],
        "head AND body": lambda t: bool(decide(t)),
        "head AND body + store": lambda t: bool(decide(t)) and in_store[t],
    }
    for name, f in rules.items():
        m = metrics(y, np.array([f(t) for t in ev], int))
        rep["variants"][name] = m
        print(f"{name:26s} {m['accuracy']:.2f}  {m['balanced_acc']:.2f}  {m['precision']:.2f}  {m['recall']:.2f}  "
              f"{m['f1']:.2f}  {m['tp']:2d} {m['fp']:2d} {m['fn']:2d}")
    rep["per_track"] = {int(t): {"label": lab.get(t, "unlabeled"), "head": score["head"].get(t),
                                 "body": score["body"].get(t), "in_store": bool(in_store[t]),
                                 "pred": "staff" if decide(t) and in_store[t] else "customer"} for t in all_t}
    Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
