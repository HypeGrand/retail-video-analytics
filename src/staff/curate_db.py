"""Automatic curation of the staff gallery (replaces picking crops by hand).

The first gallery held EVERY detection of the 21 staff tracks (870 head +
710 body crops). Many are blurred, cut off or overlap a customer, and those
crops make customers match "staff". This script keeps only clean crops,
using fixed image-quality rules. No label is used, and nothing is tuned on
the labels: the rules describe what a usable reference photo looks like.

A crop is kept when ALL hold:
  1. not occluded   - no other detected person covers > OCC_MAX of the crop.
                      Another person inside the crop mixes two appearances
                      in one embedding (the cause of #20 matching staff).
  2. pose visible   - head: >= 3 of the 5 face/ear keypoints visible;
                      body: both shoulders AND both hips visible, so the
                      crop really spans the apron area.
  3. big enough     - head side >= MIN_HEAD px, body height >= MIN_BODY px.
                      DINOv2 resizes to 224 px; tinier crops are mostly
                      upscaling blur.
  4. sharp enough   - Laplacian variance (on a fixed-size resize) not in the
                      blurriest SHARP_DROP fraction of that part's crops.
                      Motion blur removes the texture the model matches on.
Then, per track and part, at most CAP crops are kept, chosen by
farthest-point sampling on the embeddings: consecutive frames are near
duplicates, and one long track (181 crops) should not outweigh the rest.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling"))
from compare_orientation import KP_VIS  # noqa: E402

OCC_MAX = 0.15     # >15% of the crop covered by another person = mixed appearance
MIN_HEAD = 24      # px, head crop side
MIN_BODY = 40      # px, upper-body crop height
SHARP_DROP = 0.25  # drop the blurriest quarter of each part
CAP = 15           # max crops per track per part (diversity, not volume)


def overlap_frac(b, o):
    ix = max(0, min(b[2], o[2]) - max(b[0], o[0]))
    iy = max(0, min(b[3], o[3]) - max(b[1], o[1]))
    return ix * iy / max(1.0, (b[2] - b[0]) * (b[3] - b[1]))


def fps_pick(E, k):
    """Farthest-point sampling: k mutually most different rows of E."""
    if len(E) <= k:
        return list(range(len(E)))
    pick = [0]
    d = 1 - E @ E[0]
    for _ in range(k - 1):
        j = int(np.argmax(d))
        pick.append(j)
        d = np.minimum(d, 1 - E @ E[j])
    return pick


def main():
    ap = argparse.ArgumentParser()
    for k in ("db", "old_tracks", "crops", "out"):
        ap.add_argument("--" + k.replace("_", "-"), dest=k, required=True)
    a = ap.parse_args()
    z = np.load(a.db)
    d = np.load(a.old_tracks)
    rows, kpts = d["rows"], d["kpts"]
    key = {(int(r[1]), int(r[0])): i for i, r in enumerate(rows)}
    by_f = defaultdict(list)
    for i, r in enumerate(rows):
        by_f[int(r[0])].append(i)

    out, report = {}, {}
    for part, pre in (("head", "H"), ("body", "B")):
        T, F, Bx, E = z[f"{part}_track"], z[f"{part}_frame"], z[f"{part}_box"], z[f"{part}_emb"]
        why = defaultdict(int)
        ok, sharp = [], []
        for n, (t, f, b) in enumerate(zip(T, F, Bx)):
            i = key.get((int(t), int(f)))
            k = kpts[i]
            occ = max((overlap_frac(b, rows[j, 2:6]) for j in by_f[int(f)] if int(rows[j, 1]) != int(t)), default=0)
            if occ > OCC_MAX:
                why["occluded"] += 1
                continue
            vis = k[:, 2] > KP_VIS
            if part == "head" and vis[:5].sum() < 3 or part == "body" and not vis[[5, 6, 11, 12]].all():
                why["pose_not_visible"] += 1
                continue
            w, h = b[2] - b[0], b[3] - b[1]
            if (part == "head" and min(w, h) < MIN_HEAD) or (part == "body" and h < MIN_BODY):
                why["too_small"] += 1
                continue
            img = cv2.imread(str(Path(a.crops) / f"{pre}_{int(t):04d}_{int(f):05d}.jpg"), cv2.IMREAD_GRAYSCALE)
            if img is None:
                why["no_image"] += 1
                continue
            img = cv2.resize(img, (64, 64 if part == "head" else 96))
            ok.append(n)
            sharp.append(cv2.Laplacian(img, cv2.CV_64F).var())
        cut = np.quantile(sharp, SHARP_DROP) if sharp else 0
        why["blurry"] = int(sum(s < cut for s in sharp))
        ok = [n for n, s in zip(ok, sharp) if s >= cut]
        keep = []
        for t in np.unique(T[ok]):
            idx = [n for n in ok if T[n] == t]
            keep += [idx[j] for j in fps_pick(E[idx], CAP)]
        keep = sorted(keep)
        why["over_cap"] = len(ok) - len(keep)
        for f in ("emb", "track", "frame", "box"):
            out[f"{part}_{f}"] = z[f"{part}_{f}"][keep]
        tr, c = np.unique(T[keep], return_counts=True)
        report[part] = {"before": int(len(T)), "kept": len(keep), "dropped": dict(why),
                        "per_track": dict(zip(map(int, tr), map(int, c)))}
        # contact sheet for a visual check
        tiles = []
        for n in keep:
            im = cv2.imread(str(Path(a.crops) / f"{pre}_{int(T[n]):04d}_{int(F[n]):05d}.jpg"))
            im = cv2.resize(im, (72, 72 if part == "head" else 100))
            cv2.putText(im, str(int(T[n])), (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            tiles.append(im)
        cols = 20
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
        sheet = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
        Path(a.out).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(Path(a.out) / f"curated_{part}.jpg"), sheet)
    np.savez(Path(a.out) / "staff_db.npz", **out)
    (Path(a.out) / "curation_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
