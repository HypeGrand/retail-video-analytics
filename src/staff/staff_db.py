"""Staff embedding database + per-person scores (Task 3 recognition).

1. BUILD: every staff crop I picked (configs/staff_gallery.json) is
   cut into
     head       : square around the visible head keypoints (0-4)
     upper body : shoulders down to the hips (the apron area); legs are left
                  out. When no hip is visible, the box runs down 1.5 x the
                  shoulder width
   and embedded with the chosen image model (--model clip | dinov2 | osnet,
   see embedders.py; L2-normalised).
   Saved to work/staff_db/staff_db.npz (embeddings + track/frame/box).
2. SCORE: for every tracked person, up to K crops are cut the same way;
     head score = mean over the person's head crops of the max cosine
                  similarity to a DB head of ANOTHER track
     body score = the same, for upper-body crops
   A track that is itself in the DB is scored without its own entries
   (leave-one-track-out), so its score is not inflated by self-matches.
   Writes scores.json and one thumbnail per person for the threshold
   explorer. NO threshold is chosen here; thresholds are set in
   the explorer.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_orientation import KP_VIS  # noqa: E402
from eval_staff_head_body import head_box  # noqa: E402

K = 16


def upper_body_box(k, W, H):
    if not (k[5, 2] > KP_VIS and k[6, 2] > KP_VIS):
        return None
    sw = abs(k[5, 0] - k[6, 0])
    if sw < 6:
        return None
    hips = [j for j in (11, 12) if k[j, 2] > KP_VIS]
    top = min(k[5, 1], k[6, 1])
    bottom = max(k[j, 1] for j in hips) if hips else top + 1.5 * sw
    xs = [k[5, 0], k[6, 0]] + [k[j, 0] for j in hips]
    x1, x2 = min(xs) - 0.15 * sw, max(xs) + 0.15 * sw
    y1, y2 = top - 0.1 * sw, bottom + 0.1 * sw
    b = [int(max(0, x1)), int(max(0, y1)), int(min(W, x2)), int(min(H, y2))]
    return b if b[2] - b[0] >= 10 and b[3] - b[1] >= 16 else None


def main():
    ap = argparse.ArgumentParser()
    for k in ("gallery", "labels", "tracks", "video", "zones", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--model", default="clip", choices=["clip", "dinov2", "osnet"])
    ap.add_argument("--weights", required=True, help="model folder or weights file")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "thumbs").mkdir(parents=True, exist_ok=True)

    gal = [r for r in json.loads(Path(a.gallery).read_text())["refs"] if r["role"] == "staff"]
    lab = {int(r["track_id"]): r["label"] for r in csv.DictReader(open(a.labels, newline=""))}
    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    key = {(int(r[1]), int(r[0])): i for i, r in enumerate(rows)}
    all_t = [int(t) for t in np.unique(rows[:, 1])]
    store = [np.array(p, np.float32) for p in json.loads(Path(a.zones).read_text())["entrance"]["E_STORE"]]
    in_store = {t: any(any(cv2.pointPolygonTest(p, (float((r[2] + r[4]) / 2), float(r[5])), False) >= 0
                           for p in store) for r in rows[rows[:, 1] == t]) for t in all_t}

    want = {}
    for r in gal:
        i = key.get((r["track_id"], r["frame"]))
        if i is not None:
            want.setdefault(r["frame"], []).append(("db", i))
    thumb_of = {}
    for t in all_t:
        ii = np.where(rows[:, 1] == t)[0]
        thumb_of[t] = int(ii[np.argmax(rows[ii, 5] - rows[ii, 3])])
        for i in ii[np.linspace(0, len(ii) - 1, min(K, len(ii))).astype(int)]:
            want.setdefault(int(rows[i, 0]), []).append(("q", int(i)))
        want.setdefault(int(rows[thumb_of[t], 0]), []).append(("thumb", thumb_of[t]))

    C = {(s, p): [] for s in ("db", "q") for p in ("head", "body")}
    M = {k: [] for k in C}
    cap = cv2.VideoCapture(a.video)
    W, H = int(cap.get(3)), int(cap.get(4))
    fi, img = -1, None
    for f in sorted(want):
        while fi < f:
            ok, img = cap.read()
            fi += 1
        for kind, i in want[f]:
            t = int(rows[i, 1])
            if kind == "thumb":
                x1, y1, x2, y2 = rows[i, 2:6].astype(int)
                c = img[max(0, y1):y2, max(0, x1):x2]
                if c.size:
                    cv2.imwrite(str(out / "thumbs" / f"T{t:04d}.jpg"),
                                cv2.resize(c, (max(1, int(160 * c.shape[1] / c.shape[0])), 160)))
                continue
            for part, b in (("head", head_box(rows[i, 2:6], kpts[i], W, H)), ("body", upper_body_box(kpts[i], W, H))):
                if b is not None:
                    C[(kind, part)].append(cv2.cvtColor(img[b[1]:b[3], b[0]:b[2]], cv2.COLOR_BGR2RGB))
                    M[(kind, part)].append((t, int(rows[i, 0]), b))

    from embedders import make
    emb = make(a.model, a.weights)
    E = {k: emb(v) if v else None for k, v in C.items()}
    dim = next(e.shape[1] for e in E.values() if e is not None)
    E = {k: (v if v is not None else np.zeros((0, dim), np.float32)) for k, v in E.items()}
    np.savez(out / "staff_db.npz",
             head_emb=E[("db", "head")], head_track=np.array([m[0] for m in M[("db", "head")]]),
             head_frame=np.array([m[1] for m in M[("db", "head")]]), head_box=np.array([m[2] for m in M[("db", "head")]]),
             body_emb=E[("db", "body")], body_track=np.array([m[0] for m in M[("db", "body")]]),
             body_frame=np.array([m[1] for m in M[("db", "body")]]), body_box=np.array([m[2] for m in M[("db", "body")]]))
    for part in ("head", "body"):
        cs = C[("db", part)][::max(1, len(C[("db", part)]) // 24)][:24]
        tiles = [cv2.resize(cv2.cvtColor(c, cv2.COLOR_RGB2BGR), (80, 80 if part == "head" else 110)) for c in cs]
        if tiles:
            cv2.imwrite(str(out / f"db_{part}_sample.jpg"), np.hstack(tiles))

    score = {"head": {}, "body": {}}
    db_tracks = set()
    for part in ("head", "body"):
        dt = np.array([m[0] for m in M[("db", part)]])
        qt = np.array([m[0] for m in M[("q", part)]])
        db_tracks |= set(dt.tolist())
        S = E[("q", part)] @ E[("db", part)].T
        S[qt[:, None] == dt[None, :]] = -1.0
        best = S.max(1)
        for t in np.unique(qt):
            score[part][int(t)] = round(float(best[qt == t].mean()), 4)

    people = [{"track_id": t, "label": lab.get(t, "unlabeled"), "in_store": bool(in_store[t]),
               "head": score["head"].get(t), "body": score["body"].get(t), "in_db": t in db_tracks,
               "t_start": round(float(rows[rows[:, 1] == t][0, 0]) / 30, 1)} for t in all_t]
    meta = {"model": a.model, "n_db": {"head": len(C[("db", "head")]), "body": len(C[("db", "body")])},
            "db_tracks": sorted(db_tracks), "people": people}
    (out / "scores.json").write_text(json.dumps(meta, indent=1))
    (out / "scores.js").write_text("window.STAFF = " + json.dumps(meta) + ";")
    print("DB:", meta["n_db"], "from", len(db_tracks), "tracks | people scored:", len(people))


if __name__ == "__main__":
    main()
