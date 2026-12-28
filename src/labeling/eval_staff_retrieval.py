"""Retrieval-based (few-shot nearest-prototype) staff detection, Task 3.

1. Reference crops I picked (configs/staff_references.json) are
   embedded with CLIP's image encoder (L2-normalised).
2. For each body crop of a person: cosine similarity to every staff ref and
   every customer ref; the crop votes for the role whose MEAN similarity is
   higher (nearest prototype). No threshold.
3. Track = staff if more than half of its crops vote staff.
Tracks that supplied a reference are excluded from scoring. Manual labels
are used ONLY for scoring. Also scores the CLIP text-prompt method on the
same tracks, for a fair comparison.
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
from compare_orientation import metrics  # noqa: E402

K = 8


def embed(model, proc, rgb_list):
    out = []
    for i in range(0, len(rgb_list), 32):
        with torch.no_grad():
            e = model.get_image_features(**proc(images=rgb_list[i:i + 32], return_tensors="pt"))
        if not torch.is_tensor(e):
            e = e.pooler_output if hasattr(e, "pooler_output") else e[0]
        out.append(torch.nn.functional.normalize(e, dim=-1).numpy())
    return np.concatenate(out)


def crop(img, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    c = img[max(0, y1):y2, max(0, x1):x2]
    return None if c.size == 0 else cv2.cvtColor(c, cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--text-scores", required=True, help="staff_zero_shot json (text-prompt CLIP)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    refs = json.loads(Path(a.refs).read_text())["refs"]
    ref_tracks = {r["track_id"] for r in refs}
    lab = {int(r["track_id"]): r["label"] for r in csv.DictReader(open(a.labels, newline=""))
           if r["label"] in ("staff", "customer")}
    rows = np.load(a.tracks)["rows"]
    want = {}
    for r in refs:
        want.setdefault(int(r["frame"]), []).append(("ref", r))
    for t in lab:
        ii = np.where(rows[:, 1] == t)[0]
        for i in ii[np.linspace(0, len(ii) - 1, min(K, len(ii))).astype(int)]:
            want.setdefault(int(rows[i, 0]), []).append(("trk", (t, rows[i, 2:6])))

    ref_img, ref_role, trk_img, trk_id = [], [], [], []
    cap = cv2.VideoCapture(a.video)
    fi, img = -1, None
    for f in sorted(want):
        while fi < f:
            ok, img = cap.read()
            fi += 1
        for kind, x in want[f]:
            if kind == "ref":
                c = crop(img, x["box"])
                if c is not None:
                    ref_img.append(c); ref_role.append(x["role"])
            else:
                c = crop(img, x[1])
                if c is not None:
                    trk_img.append(c); trk_id.append(x[0])

    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(a.clip).eval()
    proc = CLIPProcessor.from_pretrained(a.clip)
    R = embed(model, proc, ref_img)
    T = embed(model, proc, trk_img)
    role = np.array(ref_role)
    sim = T @ R.T
    s_staff = sim[:, role == "staff"].mean(1)
    s_cust = sim[:, role == "customer"].mean(1)
    vote = (s_staff > s_cust).astype(int)

    trk_id = np.array(trk_id)
    text = {int(t): v["clip"] for t, v in json.loads(Path(a.text_scores).read_text())["per_track"].items()}
    eval_t = sorted(t for t in lab if t not in ref_tracks and t in set(trk_id.tolist()))
    y = np.array([lab[t] == "staff" for t in eval_t], int)
    frac = np.array([vote[trk_id == t].mean() for t in eval_t])
    margin = np.array([(s_staff - s_cust)[trk_id == t].mean() for t in eval_t])
    p_ret = (frac > 0.5).astype(int)
    p_txt = np.array([text.get(t, 0) > 0.5 for t in eval_t], int)
    rep = {"n_refs": {"staff": int((role == "staff").sum()), "customer": int((role == "customer").sum())},
           "ref_tracks_excluded": sorted(ref_tracks), "n_eval_tracks": len(eval_t), "n_eval_staff": int(y.sum()),
           "retrieval": metrics(y, p_ret), "clip_text_same_tracks": metrics(y, p_txt),
           "per_track": {int(t): {"label": lab[t], "staff_vote_frac": round(float(fr), 3),
                                  "mean_margin": round(float(m), 4), "pred": "staff" if p else "customer"}
                         for t, fr, m, p in zip(eval_t, frac, margin, p_ret)}}
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print("refs", rep["n_refs"], "| excluded tracks", len(ref_tracks), "| eval tracks", len(eval_t), "staff", int(y.sum()))
    print(f"{'method':22s} acc   bal   prec  rec   f1    tp fp fn")
    for k in ("retrieval", "clip_text_same_tracks"):
        m = rep[k]
        print(f"{k:22s} {m['accuracy']:.2f}  {m['balanced_acc']:.2f}  {m['precision']:.2f}  {m['recall']:.2f}  "
              f"{m['f1']:.2f}  {m['tp']:2d} {m['fp']:2d} {m['fn']:2d}")


if __name__ == "__main__":
    main()
