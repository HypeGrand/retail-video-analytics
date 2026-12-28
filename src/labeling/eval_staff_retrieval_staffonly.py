"""Staff-only retrieval (one-class), full-body crops, Task 3.

References: only the STAFF crops from configs/staff_references.json (my
picks from tracks 3, 359 and 591). No customer references.
  - crop score = max cosine similarity (CLIP image embedding) to any staff
    reference, i.e. its nearest staff example;
  - track score = mean crop score over up to K = 8 full-body crops (no
    body-visibility filter; head-only crops are allowed);
  - cut-off = Otsu split of the track scores of ALL non-reference tracks,
    computed without labels, so nothing is tuned on labels.
Reference tracks are excluded from scoring. Labels are used ONLY for
scoring. ROC-AUC (threshold-free) is reported for retrieval and for CLIP
text on the same tracks.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from compare_orientation import metrics  # noqa: E402
from eval_staff_retrieval import crop, embed  # noqa: E402

K = 8


def otsu(x, bins=256):
    h, e = np.histogram(x, bins=bins)
    c = (e[:-1] + e[1:]) / 2
    w = np.cumsum(h)
    m = np.cumsum(h * c)
    best, thr = -1, c[0]
    for i in range(1, len(h)):
        w0, w1 = w[i - 1], w[-1] - w[i - 1]
        if w0 == 0 or w1 == 0:
            continue
        mu0, mu1 = m[i - 1] / w0, (m[-1] - m[i - 1]) / w1
        v = w0 * w1 * (mu0 - mu1) ** 2
        if v > best:
            best, thr = v, c[i - 1]
    return float(thr)


def auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum())
                 / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--text-scores", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    refs = [r for r in json.loads(Path(a.refs).read_text())["refs"] if r["role"] == "staff"]
    ref_tracks = {r["track_id"] for r in refs}
    lab = {int(r["track_id"]): r["label"] for r in csv.DictReader(open(a.labels, newline=""))}
    rows = np.load(a.tracks)["rows"]
    all_t = [int(t) for t in np.unique(rows[:, 1]) if int(t) not in ref_tracks]

    want = {}
    for r in refs:
        want.setdefault(int(r["frame"]), []).append(("ref", r["box"], None))
    for t in all_t:
        ii = np.where(rows[:, 1] == t)[0]
        for i in ii[np.linspace(0, len(ii) - 1, min(K, len(ii))).astype(int)]:
            want.setdefault(int(rows[i, 0]), []).append(("trk", rows[i, 2:6], t))

    ref_img, trk_img, trk_id = [], [], []
    cap = cv2.VideoCapture(a.video)
    fi, img = -1, None
    for f in sorted(want):
        while fi < f:
            ok, img = cap.read()
            fi += 1
        for kind, box, t in want[f]:
            c = crop(img, box)
            if c is None:
                continue
            if kind == "ref":
                ref_img.append(c)
            else:
                trk_img.append(c); trk_id.append(t)

    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(a.clip).eval()
    proc = CLIPProcessor.from_pretrained(a.clip)
    R, T = embed(model, proc, ref_img), embed(model, proc, trk_img)
    crop_s = (T @ R.T).max(1)
    trk_id = np.array(trk_id)
    score = {t: float(crop_s[trk_id == t].mean()) for t in all_t if (trk_id == t).any()}
    thr = otsu(np.array(list(score.values())))

    text = {int(t): v["clip"] for t, v in json.loads(Path(a.text_scores).read_text())["per_track"].items()}
    ev = [t for t in score if lab.get(t) in ("staff", "customer")]
    y = np.array([lab[t] == "staff" for t in ev], int)
    s_ret = np.array([score[t] for t in ev])
    s_txt = np.array([text.get(t, 0.0) for t in ev])
    rep = {"n_staff_refs": len(ref_img), "ref_tracks_excluded": sorted(ref_tracks),
           "otsu_threshold": round(thr, 4), "n_eval": len(ev), "n_eval_staff": int(y.sum()),
           "retrieval": metrics(y, (s_ret > thr).astype(int)), "retrieval_auc": auc(y, s_ret),
           "clip_text": metrics(y, (s_txt > 0.5).astype(int)), "clip_text_auc": auc(y, s_txt),
           "per_track": {int(t): {"label": lab.get(t, "unlabeled"), "score": round(score[t], 4),
                                  "pred": "staff" if score[t] > thr else "customer"} for t in score}}
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(f"staff refs {len(ref_img)} | eval {len(ev)} (staff {int(y.sum())}) | Otsu thr {thr:.4f}")
    print(f"{'method':12s} acc   bal   prec  rec   f1    tp fp fn   AUC")
    for k in ("retrieval", "clip_text"):
        m = rep[k]
        print(f"{k:12s} {m['accuracy']:.2f}  {m['balanced_acc']:.2f}  {m['precision']:.2f}  {m['recall']:.2f}  "
              f"{m['f1']:.2f}  {m['tp']:2d} {m['fp']:2d} {m['fn']:2d}  {rep[k + '_auc']:.3f}")
    for g in ("staff", "customer"):
        v = s_ret[y == (g == "staff")]
        print(g, "retrieval score median %.3f min %.3f max %.3f" % (np.median(v), v.min(), v.max()))


if __name__ == "__main__":
    main()
