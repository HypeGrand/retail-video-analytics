"""Retrieval on CLOTHING crops (torso = shoulders to hips), Task 3.

Same references as eval_staff_retrieval.py (configs/staff_references.json),
but every crop, reference or query, is the torso box from keypoints
(torso_box in eval_staff_torso.py), so mostly the garment is compared.
Rule fixed before scoring:
  - a crop votes staff if its mean cosine similarity to the staff refs is
    above that to the customer refs;
  - a track is staff if more than half of its valid crops vote staff;
  - a track with no valid torso crop is predicted customer.
Reference tracks are excluded from scoring. Labels are used ONLY for
scoring.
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
from eval_staff_retrieval import embed  # noqa: E402
from eval_staff_torso import torso_box  # noqa: E402

K = 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--text-scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheet", default=None, help="save a sheet of the reference torso crops")
    a = ap.parse_args()

    refs = json.loads(Path(a.refs).read_text())["refs"]
    ref_tracks = {r["track_id"] for r in refs}
    lab = {int(r["track_id"]): r["label"] for r in csv.DictReader(open(a.labels, newline=""))
           if r["label"] in ("staff", "customer")}
    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    key = {(int(r[1]), int(r[0])): i for i, r in enumerate(rows)}

    want = {}
    for r in refs:
        i = key.get((r["track_id"], r["frame"]))
        if i is not None:
            want.setdefault(r["frame"], []).append(("ref", i, r["role"]))
    for t in lab:
        if t in ref_tracks:
            continue
        ii = np.where(rows[:, 1] == t)[0]
        for i in ii[np.linspace(0, len(ii) - 1, min(K, len(ii))).astype(int)]:
            want.setdefault(int(rows[i, 0]), []).append(("trk", int(i), t))

    ref_img, ref_role, trk_img, trk_id = [], [], [], []
    cap = cv2.VideoCapture(a.video)
    W, H = int(cap.get(3)), int(cap.get(4))
    fi, img = -1, None
    for f in sorted(want):
        while fi < f:
            ok, img = cap.read()
            fi += 1
        for kind, i, x in want[f]:
            b = torso_box(kpts[i], W, H)
            if b is None:
                continue
            c = cv2.cvtColor(img[b[1]:b[3], b[0]:b[2]], cv2.COLOR_BGR2RGB)
            if kind == "ref":
                ref_img.append(c); ref_role.append(x)
            else:
                trk_img.append(c); trk_id.append(x)

    if a.sheet:
        tiles = [cv2.resize(cv2.cvtColor(c, cv2.COLOR_RGB2BGR), (110, 140)) for c in ref_img]
        for c, rl in zip(tiles, ref_role):
            cv2.rectangle(c, (0, 0), (109, 139), (48, 114, 244) if rl == "staff" else (224, 125, 37), 3)
        while len(tiles) % 10:
            tiles.append(np.full((140, 110, 3), 255, np.uint8))
        cv2.imwrite(a.sheet, np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)]))

    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(a.clip).eval()
    proc = CLIPProcessor.from_pretrained(a.clip)
    R, T = embed(model, proc, ref_img), embed(model, proc, trk_img)
    role = np.array(ref_role)
    sim = T @ R.T
    margin = sim[:, role == "staff"].mean(1) - sim[:, role == "customer"].mean(1)
    trk_id = np.array(trk_id)

    text = {int(t): v["clip"] for t, v in json.loads(Path(a.text_scores).read_text())["per_track"].items()}
    eval_t = sorted(t for t in lab if t not in ref_tracks)
    y = np.array([lab[t] == "staff" for t in eval_t], int)
    frac = np.array([(margin[trk_id == t] > 0).mean() if (trk_id == t).any() else 0.0 for t in eval_t])
    p_ret = (frac > 0.5).astype(int)
    p_txt = np.array([text.get(t, 0) > 0.5 for t in eval_t], int)
    rep = {"n_refs_with_torso": {"staff": int((role == "staff").sum()), "customer": int((role == "customer").sum())},
           "n_eval_tracks": len(eval_t), "n_eval_staff": int(y.sum()),
           "tracks_without_torso_crop": int(sum(1 for t in eval_t if not (trk_id == t).any())),
           "retrieval_torso": metrics(y, p_ret), "clip_text_same_tracks": metrics(y, p_txt),
           "per_track": {int(t): {"label": lab[t], "staff_vote_frac": round(float(fr), 3),
                                  "pred": "staff" if p else "customer"} for t, fr, p in zip(eval_t, frac, p_ret)}}
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print("refs with torso", rep["n_refs_with_torso"], "| eval", len(eval_t), "staff", int(y.sum()),
          "| no torso crop", rep["tracks_without_torso_crop"])
    print(f"{'method':22s} acc   bal   prec  rec   f1    tp fp fn")
    for k in ("retrieval_torso", "clip_text_same_tracks"):
        m = rep[k]
        print(f"{k:22s} {m['accuracy']:.2f}  {m['balanced_acc']:.2f}  {m['precision']:.2f}  {m['recall']:.2f}  "
              f"{m['f1']:.2f}  {m['tp']:2d} {m['fp']:2d} {m['fn']:2d}")


if __name__ == "__main__":
    main()
