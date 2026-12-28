"""Staff-only retrieval using ALL staff crops I picked.

References: every crop in references_user_all.json (role == staff), i.e.
the head and full-body crops from 21 tracks. Because these tracks are also
being scored, each track is scored LEAVE-ONE-TRACK-OUT: its own reference
crops are removed before computing its similarity.
  crop score  = max cosine similarity (CLIP image embedding) to a reference
                crop from a different track
  track score = mean crop score over up to K = 8 crops (no body filter)
Cut-offs:
  otsu    : Otsu split of all track scores (no labels)
  ref-min : lowest leave-one-out score among the reference tracks (uses
            my staff picks, NOT staff_labels.csv)
Each cut-off is also scored with the E_STORE rule. staff_labels.csv is used
only for scoring.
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
from eval_staff_retrieval_staffonly import auc, otsu  # noqa: E402

K = 8


def main():
    ap = argparse.ArgumentParser()
    for k in ("refs", "labels", "tracks", "video", "clip", "zones", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()

    refs = [r for r in json.loads(Path(a.refs).read_text())["refs"] if r["role"] == "staff"]
    lab = {int(r["track_id"]): r["label"] for r in csv.DictReader(open(a.labels, newline=""))}
    rows = np.load(a.tracks)["rows"]
    all_t = [int(t) for t in np.unique(rows[:, 1])]
    store = [np.array(p, np.float32) for p in json.loads(Path(a.zones).read_text())["entrance"]["E_STORE"]]
    in_store = {t: any(any(cv2.pointPolygonTest(p, (float((r[2] + r[4]) / 2), float(r[5])), False) >= 0
                           for p in store) for r in rows[rows[:, 1] == t]) for t in all_t}

    want = {}
    for r in refs:
        want.setdefault(int(r["frame"]), []).append(("ref", r["box"], r["track_id"]))
    for t in all_t:
        ii = np.where(rows[:, 1] == t)[0]
        for i in ii[np.linspace(0, len(ii) - 1, min(K, len(ii))).astype(int)]:
            want.setdefault(int(rows[i, 0]), []).append(("trk", rows[i, 2:6], t))

    ref_img, ref_t, trk_img, trk_t = [], [], [], []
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
                ref_img.append(c); ref_t.append(t)
            else:
                trk_img.append(c); trk_t.append(t)

    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(a.clip).eval()
    proc = CLIPProcessor.from_pretrained(a.clip)
    R, T = embed(model, proc, ref_img), embed(model, proc, trk_img)
    ref_t, trk_t = np.array(ref_t), np.array(trk_t)
    S = T @ R.T
    S[trk_t[:, None] == ref_t[None, :]] = -1.0
    crop_s = S.max(1)
    score = {t: float(crop_s[trk_t == t].mean()) for t in all_t if (trk_t == t).any()}
    ref_tracks = sorted(set(ref_t.tolist()))
    cut = {"otsu": otsu(np.array(list(score.values()))), "ref-min": min(score[t] for t in ref_tracks)}

    ev = [t for t in score if lab.get(t) in ("staff", "customer")]
    y = np.array([lab[t] == "staff" for t in ev], int)
    s = np.array([score[t] for t in ev])
    rep = {"n_refs": len(ref_img), "ref_tracks": ref_tracks, "cutoffs": {k: round(v, 4) for k, v in cut.items()},
           "auc": auc(y, s), "variants": {},
           "ref_tracks_labeled_customer": [t for t in ref_tracks if lab.get(t) == "customer"]}
    print(f"refs {len(ref_img)} from {len(ref_tracks)} tracks | AUC {rep['auc']:.3f} | cut-offs {rep['cutoffs']}")
    print("reference tracks labelled customer in staff_labels.csv:", rep["ref_tracks_labeled_customer"])
    print(f"{'variant':22s} acc   bal   prec  rec   f1    tp fp fn")
    for cname, thr in cut.items():
        for use_store in (False, True):
            name = cname + (" + store" if use_store else "")
            pred = np.array([(score[t] >= thr) and (in_store[t] or not use_store) for t in ev], int)
            m = metrics(y, pred)
            rep["variants"][name] = m
            print(f"{name:22s} {m['accuracy']:.2f}  {m['balanced_acc']:.2f}  {m['precision']:.2f}  {m['recall']:.2f}  "
                  f"{m['f1']:.2f}  {m['tp']:2d} {m['fp']:2d} {m['fn']:2d}")
    rep["per_track"] = {int(t): {"label": lab.get(t, "unlabeled"), "score": round(v, 4), "in_store": bool(in_store[t]),
                                 "pred": "staff" if v >= cut["otsu"] and in_store[t] else "customer"}
                        for t, v in score.items()}
    Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
