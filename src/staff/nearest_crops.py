"""For given (new-track) people, show which staff-DB crops they match best.

For up to K detections per person the head and upper-body crops are cut
(same rules as staff_db.py), embedded, and matched to the DB (excluding the
person's own old tracks, as in leave-one-track-out). Prints, per person and
part, how often each DB crop ID (H001.. / B001.., numbering of the DB given)
was the best match, and writes a contact sheet: the person's crops, then the
top matched DB crops with their ID and mean similarity.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling"))
from eval_staff_head_body import head_box  # noqa: E402
from staff_db import upper_body_box  # noqa: E402
from embedders import make  # noqa: E402

K = 16
ap = argparse.ArgumentParser()
for k in ("db_dir", "tracks", "scores", "video", "crops", "ids", "out"):
    ap.add_argument("--" + k.replace("_", "-"), dest=k, required=True)
ap.add_argument("--weights", default="models/dinov2-small")
a = ap.parse_args()
z = np.load(Path(a.db_dir) / "staff_db.npz")
P = {p["track_id"]: p for p in json.loads(Path(a.scores).read_text())["people"]}
ids = [int(x) for x in a.ids.split(",")]
d = np.load(a.tracks)
rows, kpts = d["rows"], d["kpts"]
want = defaultdict(list)
for t in ids:
    ii = np.where(rows[:, 1] == t)[0]
    for i in ii[np.linspace(0, len(ii) - 1, min(K, len(ii))).astype(int)]:
        want[int(rows[i, 0])].append(int(i))
cap = cv2.VideoCapture(a.video)
W, H = int(cap.get(3)), int(cap.get(4))
Q = defaultdict(list)
fi = -1
for f in sorted(want):
    while fi < f:
        ok, img = cap.read()
        fi += 1
    for i in want[f]:
        t = int(rows[i, 1])
        for part, b in (("head", head_box(rows[i, 2:6], kpts[i], W, H)), ("body", upper_body_box(kpts[i], W, H))):
            if b is not None:
                Q[(t, part)].append(cv2.cvtColor(img[b[1]:b[3], b[0]:b[2]], cv2.COLOR_BGR2RGB))
emb = make("dinov2", a.weights)
blocks, report = [], {}
for t in ids:
    own = set(P[t].get("old_ids", []))
    for part, pre in (("head", "H"), ("body", "B")):
        if not Q[(t, part)]:
            continue
        E = emb(Q[(t, part)])
        S = E @ z[f"{part}_emb"].T
        S[:, np.isin(z[f"{part}_track"], list(own))] = -1
        best = S.argmax(1)
        cnt = defaultdict(list)
        for q, j in enumerate(best):
            cnt[int(j)].append(float(S[q, j]))
        top = sorted(cnt.items(), key=lambda kv: -len(kv[1]))
        report[f"{t}_{part}"] = {f"{pre}{j + 1:03d}": {"n_best": len(v), "mean_sim": round(np.mean(v), 3),
                                                      "track": int(z[f"{part}_track"][j])} for j, v in top}
        sz = (110, 110 if part == "head" else 150)
        qt = [cv2.resize(cv2.cvtColor(c, cv2.COLOR_RGB2BGR), sz) for c in Q[(t, part)][:8]]
        dt = []
        for j, v in top[:8]:
            im = cv2.imread(str(Path(a.crops) / f"{pre}_{int(z[f'{part}_track'][j]):04d}_{int(z[f'{part}_frame'][j]):05d}.jpg"))
            im = cv2.resize(im, sz)
            cv2.rectangle(im, (0, 0), (sz[0], 18), (255, 255, 255), -1)
            cv2.putText(im, f"{pre}{j + 1:03d} x{len(v)}", (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1)
            dt.append(im)
        gap = np.full((sz[1], 30, 3), 255, np.uint8)
        row = np.hstack(qt + [gap] + dt)
        lab = np.full((24, row.shape[1], 3), 255, np.uint8)
        cv2.putText(lab, f"#{t} ({P[t]['label']}) {part}: its crops | best-matching DB crops (xN = best match for N of its crops)",
                    (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        blocks += [lab, row]
w = max(b.shape[1] for b in blocks)
blocks = [np.hstack([b, np.full((b.shape[0], w - b.shape[1], 3), 255, np.uint8)]) for b in blocks]
cv2.imwrite(a.out, np.vstack(blocks))
print(json.dumps(report, indent=1))
