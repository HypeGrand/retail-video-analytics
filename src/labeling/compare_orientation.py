"""Compare head / body orientation models against manual labels.

Inputs
  --labels   orientation_labels.csv exported from label_tool.html
  --tracks   tracks.npz from extract_tracks.py (rows + 17 COCO keypoints)
  --heads    folder of head crops (<sample_id>.png) from build_samples.py

Target: "toward_store" vs "not_toward_store" (camera sits inside the store
looking out, so facing the store ~= facing the camera).

Validation: 5-fold group k-fold by track_id, so samples of one person never sit in
both train and test (consecutive frames of one person are near-duplicates;
mixing them would inflate accuracy).

Metrics: accuracy, balanced accuracy, precision / recall / F1 of the
"toward" class. Classes are imbalanced, so plain accuracy alone is
misleading: the majority-class baseline is reported for reference.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

KP_VIS = 0.3  # keypoint "visible" if confidence > 0.3: below it YOLO-pose places occluded joints by guess; fixed a priori
NOSE, LEYE, REYE, LEAR, REAR, LSH, RSH = 0, 1, 2, 3, 4, 5, 6
LHIP, RHIP = 11, 12


def load_labels(path):
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(l for l in f if not l.startswith("#")):
            if r.get("skip"):
                continue
            out.append(r)
    return out


def index_tracks(npz):
    d = np.load(npz)
    rows, kpts = d["rows"], d["kpts"]
    idx = {(int(r[1]), int(r[0])): i for i, r in enumerate(rows)}
    by_track = {}
    for i, r in enumerate(rows):
        by_track.setdefault(int(r[1]), []).append(i)
    for t in by_track:
        by_track[t].sort(key=lambda i: rows[i][0])
    return rows, kpts, idx, by_track


def velocity(rows, track_rows, i, k=3):
    """Foot-point velocity (px/frame) normalised by box height, using up to
    k detections on each side of row i."""
    pos = track_rows.index(i)
    a = track_rows[max(0, pos - k)]
    b = track_rows[min(len(track_rows) - 1, pos + k)]
    if a == b:
        return 0.0, 0.0
    fa, fb = rows[a], rows[b]
    dt = max(fb[0] - fa[0], 1)
    h = max(rows[i][5] - rows[i][3], 1)
    vx = ((fb[2] + fb[4]) / 2 - (fa[2] + fa[4]) / 2) / dt / h
    vy = (fb[5] - fa[5]) / dt / h
    return vx, vy


def kp_features(row, kp, vx, vy):
    x1, y1, x2, y2 = row[2:6]
    w, h = max(x2 - x1, 1), max(y2 - y1, 1)
    cx = (x1 + x2) / 2
    f = []
    for j in range(17):
        x, y, c = kp[j]
        vis = c > KP_VIS
        f += [(x - cx) / w if vis else 0.0, (y - y1) / h if vis else 0.0, c]

    def dx(a, b):  # signed horizontal gap, person-left minus person-right
        if kp[a, 2] > KP_VIS and kp[b, 2] > KP_VIS:
            return (kp[a, 0] - kp[b, 0]) / w
        return 0.0

    shw = dx(LSH, RSH)
    nose_off = 0.0
    if kp[NOSE, 2] > KP_VIS and kp[LSH, 2] > KP_VIS and kp[RSH, 2] > KP_VIS:
        mid = (kp[LSH, 0] + kp[RSH, 0]) / 2
        nose_off = (kp[NOSE, 0] - mid) / w
    f += [shw, dx(LHIP, RHIP), dx(LEAR, REAR), dx(LEYE, REYE), nose_off,
          vx, vy, abs(vx), w / h]
    return np.array(f, dtype=np.float32)


def hog_feature(path, cell=8, bins=9):
    """Minimal HOG (OpenCV 5 dropped HOGDescriptor): 32x32 grey crop,
    4x4 cells of 8 px, 9 unsigned orientation bins, magnitude-weighted,
    L2-normalised per cell."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180.0)
    b = np.minimum((ang / (180.0 / bins)).astype(int), bins - 1)
    feats = []
    for cy in range(0, 32, cell):
        for cx in range(0, 32, cell):
            h = np.bincount(b[cy:cy + cell, cx:cx + cell].ravel(),
                            mag[cy:cy + cell, cx:cx + cell].ravel(), bins)
            feats.append(h / (np.linalg.norm(h) + 1e-6))
    return np.concatenate(feats).astype(np.float32)


# ---- rule-based models (no training) ----
def rule_head(kp):
    """Face visible: nose and both eyes confidently detected."""
    return int(kp[NOSE, 2] > KP_VIS and kp[LEYE, 2] > KP_VIS
               and kp[REYE, 2] > KP_VIS)


def rule_body(kp):
    """Facing camera: person's left shoulder appears to the image right of
    the right shoulder (COCO left/right are the person's own sides)."""
    if kp[LSH, 2] > KP_VIS and kp[RSH, 2] > KP_VIS:
        return int(kp[LSH, 0] > kp[RSH, 0])
    return 0


# sklearn is not used: Windows Smart App Control blocks its freshly
# downloaded DLLs on the dev laptop, so the few pieces needed are written
# with numpy / torch (already installed for YOLO).
def metrics(y, p):
    tp = int(((p == 1) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": (tp + tn) / len(y), "balanced_acc": (rec + spec) / 2,
            "precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def group_kfold(groups, n_splits=5):
    """Like sklearn GroupKFold: greedily balance sample counts per fold;
    one group (person) never spans two folds."""
    ug, cnt = np.unique(groups, return_counts=True)
    fold_of, load = {}, np.zeros(n_splits)
    for gi in np.argsort(-cnt):
        f = int(load.argmin()); fold_of[ug[gi]] = f; load[f] += cnt[gi]
    fid = np.array([fold_of[x] for x in groups])
    for f in range(n_splits):
        yield np.where(fid != f)[0], np.where(fid == f)[0]


class TorchClassifier:
    """Class-weighted binary classifier. hidden=0 -> logistic regression
    (L2 via weight_decay); hidden>0 -> one-hidden-layer MLP."""

    def __init__(self, hidden=0, wd=1e-2, epochs=400, seed=0):
        self.hidden, self.wd, self.epochs, self.seed = hidden, wd, epochs, seed

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        d = X.shape[1]
        self.net = (torch.nn.Linear(d, 1) if not self.hidden else
                    torch.nn.Sequential(torch.nn.Linear(d, self.hidden),
                                        torch.nn.ReLU(), torch.nn.Dropout(0.3),
                                        torch.nn.Linear(self.hidden, 1)))
        pos = max(float(yt.sum()), 1.0)
        lossf = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor((len(yt) - pos) / pos))
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-2,
                               weight_decay=self.wd)
        self.net.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            lossf(self.net(Xt).squeeze(1), yt).backward()
            opt.step()
        return self

    def predict(self, X):
        self.net.eval()
        with torch.no_grad():
            Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
            return (self.net(Xt).squeeze(1) > 0).numpy().astype(int)


def cv_predict(make_model, X, y, groups, n_splits=5):
    p = np.zeros_like(y)
    for tr, te in group_kfold(groups, n_splits):
        if len(set(y[tr])) < 2:
            p[te] = y[tr][0]
            continue
        m = make_model()
        m.fit(X[tr], y[tr])
        p[te] = m.predict(X[te])
    return p


def whenet_angles(model_path, heads_dir, sample_ids):
    """WHENet (Zhou & Gregson 2020) via onnxruntime. Input: head crop,
    RGB, 224x224, 0-255 float (normalisation is inside the '_prepost'
    ONNX). Output: yaw, roll, pitch in degrees; yaw 0 = facing camera."""
    import onnxruntime as ort
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    out = []
    for sid in sample_ids:
        im = cv2.imread(str(Path(heads_dir) / f"{sid}.png"))
        x = cv2.resize(im, (224, 224), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
        x = x.transpose(2, 0, 1)[None].astype(np.float32)
        out.append(sess.run(None, {name: x})[0][0])
    return np.array(out, dtype=np.float32)  # (n, 3): yaw, roll, pitch


def cv_threshold(score, y, groups, grid, n_splits=5):
    """Predict 1 when score <= t. t is chosen on the training folds only
    (max balanced accuracy), then applied to the held-out fold."""
    p, chosen = np.zeros_like(y), []
    for tr, te in group_kfold(groups, n_splits):
        best = max(grid, key=lambda t: metrics(y[tr], (score[tr] <= t).astype(int))["balanced_acc"])
        chosen.append(float(best))
        p[te] = (score[te] <= best).astype(int)
    return p, chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--heads", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--whenet", default=None, help="WHENet ONNX path (optional)")
    a = ap.parse_args()

    labels = load_labels(a.labels)
    rows, kpts, idx, by_track = index_tracks(a.tracks)

    K, H, yh, yb, g, kept, rule_h, rule_b = [], [], [], [], [], [], [], []
    for r in labels:
        key = (int(r["track_id"]), int(r["frame"]))
        if key not in idx:
            continue
        i = idx[key]
        hf = hog_feature(Path(a.heads) / f"{r['sample_id']}.png")
        if hf is None:
            continue
        vx, vy = velocity(rows, by_track[key[0]], i)
        K.append(kp_features(rows[i], kpts[i], vx, vy))
        H.append(hf)
        yh.append(int(r["head_label"] == "toward_store"))
        yb.append(int(r["body_label"] == "toward_store"))
        g.append(key[0])
        rule_h.append(rule_head(kpts[i]))
        rule_b.append(rule_body(kpts[i]))
        kept.append(r["sample_id"])

    K, H = np.stack(K), np.stack(H)
    KH = np.hstack([K, H])
    g = np.array(g)
    W = KW = None
    if a.whenet:
        W = whenet_angles(a.whenet, a.heads, kept)
        yaw = W[:, :1]
        KW = np.hstack([K, np.abs(yaw), np.cos(np.radians(yaw)), W[:, 2:3]])
        np.save(Path(a.out).with_suffix(".whenet.npy"), W)
    targets = {"head": (np.array(yh), np.array(rule_h)),
               "body": (np.array(yb), np.array(rule_b))}

    lr = lambda: TorchClassifier(hidden=0)
    mlp = lambda: TorchClassifier(hidden=32)

    report = {"n_samples": len(kept), "n_tracks": int(len(set(g))),
              "cv": "group k-fold (5) by track_id", "results": {}}
    for name, (y, rule) in targets.items():
        res = {}
        res["M0 majority baseline"] = metrics(y, np.full_like(y, np.bincount(y).argmax()))
        res["M1 keypoint rule (no training)"] = metrics(y, rule)
        res["M2 logistic reg, keypoints+motion"] = metrics(y, cv_predict(lr, K, y, g))
        res["M3 small MLP, keypoints+motion"] = metrics(y, cv_predict(mlp, K, y, g))
        res["M4 logistic reg, head-crop HOG"] = metrics(y, cv_predict(lr, H, y, g))
        res["M5 small MLP, keypoints+motion+HOG"] = metrics(y, cv_predict(mlp, KH, y, g))
        if W is not None:
            p, ts = cv_threshold(np.abs(W[:, 0]), y, g, np.arange(10, 95, 5))
            res["M6 WHENet |yaw| <= t (t from train folds)"] = dict(metrics(y, p), thresholds=ts)
            res["M7 logistic reg, keypoints+motion+WHENet"] = metrics(y, cv_predict(lr, KW, y, g))
        report["results"][name] = {"positives": int(y.sum()), "models": res}

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(f"samples={len(kept)} tracks={len(set(g))}")
    for name, rr in report["results"].items():
        print(f"\n[{name}] toward={rr['positives']}/{len(kept)}")
        print(f"{'model':42s} acc   bal   prec  rec   f1")
        for m, v in rr["models"].items():
            print(f"{m:42s} {v['accuracy']:.2f}  {v['balanced_acc']:.2f}  "
                  f"{v['precision']:.2f}  {v['recall']:.2f}  {v['f1']:.2f}")


if __name__ == "__main__":
    main()
