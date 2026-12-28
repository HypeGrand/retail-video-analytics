"""Staff recognition for the pipeline (Task 3, entrance.mp4). Zero training.

Staff wear an apron; the store's staff member is enrolled once as a gallery
of DINOv2 image embeddings (models/staff_gallery/dinov2_staff_gallery.npz:
curated head + upper-body crops, plus a few known-customer examples).
This is retrieval, like a face-ID enrolment but on head/apron appearance:
no model is trained, and the gallery is fixed before the video is processed.

Per tracked person:
  1. up to K detections spread over the track are cut into a head crop and
     an upper-body (apron) crop (staff_db.py / eval_staff_head_body.py);
  2. each crop is embedded with DINOv2-small (L2-normalised);
  3. head score = mean over the person's head crops of the max cosine
     similarity to the gallery's staff head crops; body score the same;
  4. staff  = head >= T_head AND body >= T_body (if only one part is visible,
     that part decides), AND the person entered E_STORE (staff work inside),
     AND not vetoed: a person whose crops are at least as close to a known
     customer example as to the staff gallery is a customer.
Thresholds come from configs/staff_thresholds.json (set by me in the
threshold explorer). Output: {"per_track": {id: {head, body, pred}}}.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling"))
from eval_staff_head_body import head_box  # noqa: E402
from staff_db import upper_body_box  # noqa: E402
from embedders import make  # noqa: E402

K = 16  # crops per person: enough views to average out pose/blur, cheap on CPU


def main():
    ap = argparse.ArgumentParser()
    for k in ("tracks", "video", "gallery", "thresholds", "zones", "weights", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    th = json.loads(Path(a.thresholds).read_text())["dinov2"]
    store = [np.array(p, np.float32) for p in json.loads(Path(a.zones).read_text())["entrance"]["E_STORE"]]
    all_t = [int(t) for t in np.unique(rows[:, 1])]
    in_store = {t: any(any(cv2.pointPolygonTest(p, (float((r[2] + r[4]) / 2), float(r[5])), False) >= 0 for p in store)
                       for r in rows[rows[:, 1] == t]) for t in all_t}
    want = {}
    for t in all_t:
        ii = np.where(rows[:, 1] == t)[0]
        for i in ii[np.linspace(0, len(ii) - 1, min(K, len(ii))).astype(int)]:
            want.setdefault(int(rows[i, 0]), []).append(int(i))
    C, M = {"head": [], "body": []}, {"head": [], "body": []}
    cap = cv2.VideoCapture(a.video)
    W, H = int(cap.get(3)), int(cap.get(4))
    fi, img = -1, None
    for f in sorted(want):
        while fi < f:
            ok, img = cap.read()
            fi += 1
        for i in want[f]:
            for part, b in (("head", head_box(rows[i, 2:6], kpts[i], W, H)), ("body", upper_body_box(kpts[i], W, H))):
                if b is not None:
                    C[part].append(cv2.cvtColor(img[b[1]:b[3], b[0]:b[2]], cv2.COLOR_BGR2RGB))
                    M[part].append(int(rows[i, 1]))
    G = np.load(a.gallery)
    emb = make("dinov2", a.weights)
    score, neg = {"head": {}, "body": {}}, {"head": {}, "body": {}}
    for part in ("head", "body"):
        Q, qt = emb(C[part]), np.array(M[part])
        S, N = Q @ G[f"{part}_staff"].T, Q @ G[f"{part}_neg"].T if len(G[f"{part}_neg"]) else None
        for t in np.unique(qt):
            score[part][int(t)] = float(S[qt == t].max(1).mean())
            if N is not None:
                neg[part][int(t)] = float(N[qt == t].max(1).mean())

    def pred(t):
        h, b = score["head"].get(t), score["body"].get(t)
        oh = None if h is None else h >= th["head"]
        ob = None if b is None else b >= th["body"]
        r = (oh and ob) if (oh is not None and ob is not None) else (oh if oh is not None else (ob or False))
        for part, v in (("head", h), ("body", b)):
            n = neg[part].get(t)
            if v is not None and n is not None and n >= v:  # veto: closer to a known customer
                r = False
        return bool(r) and in_store[t]

    out = {"thresholds": {"head": th["head"], "body": th["body"]}, "per_track": {
        str(t): {"head": score["head"].get(t), "body": score["body"].get(t),
                 "pred": "staff" if pred(t) else "customer"} for t in all_t}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("staff tracks:", sorted(t for t in all_t if pred(t)))


if __name__ == "__main__":
    main()
