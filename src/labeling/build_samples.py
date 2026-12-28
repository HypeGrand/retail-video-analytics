"""Stage 2: turn tracked detections into a de-duplicated set of samples to label.

For every kept sample it writes:
  heads/<id>.png    raw head crop (for model testing later)
  bodies/<id>.png   raw body crop (for model testing later)
  panels/<id>.jpg   labeling panel: enlarged head | body | scene context
and samples.csv + samples.js (data for the labeling page).

De-duplication ("take out the similar ones")
--------------------------------------------
Consecutive frames of the same person are almost identical, so labeling all of
them wastes time. Inside each track we keep a sample only if it differs enough
from every sample already kept for that track. "Differs" combines two signals:
  1. pose change  - positions of nose/eyes/ears/shoulders relative to the head
                    and body box (this moves when the head or body rotates)
  2. look change  - a small grey-scale thumbnail of the head (face visible vs
                    back of head looks different even when keypoints are weak)
Each distance is divided by its median frame-to-frame change inside tracks, so
1.0 means "about as much change as one typical sampled-frame step".
--tau is the minimum combined change for a new sample. It is a data-reduction
setting, not a behavioral rule: the script prints how many samples each tau
value would keep so the value can be chosen from the numbers.

Different tracks are never merged: different people are different evidence.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

HEAD_KP = [0, 1, 2, 3, 4]          # nose, l-eye, r-eye, l-ear, r-ear (COCO)
BODY_KP = [5, 6, 11, 12]           # shoulders, hips
KP_VIS = 0.3                       # keypoint counted "visible" above this model score
                                   # (ultralytics' own plotting default is 0.5; lower
                                   # here so far-away heads still get a position)


def head_box(box, kp):
    """Square head box. Center from visible head keypoints, else top of person box.
    Size from person box: an adult head is roughly 1/7-1/8 of standing height;
    we take a generous 0.2*h (or 0.5*w for cut-off/seated boxes) so the crop
    includes hair/ears, which matter for judging rotation."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    s = max(0.2 * h, 0.5 * w, 16.0)
    s = min(s, max(h, 16.0))
    # Prefer a size from the person's own keypoints when available: a head is
    # about half a shoulder width; 0.9x shoulder width leaves margin for hair.
    # The person-box fallback is too big for seated/merged boxes.
    if kp[5, 2] > KP_VIS and kp[6, 2] > KP_VIS:
        sw = float(np.hypot(*(kp[5, :2] - kp[6, :2])))
        if sw > 4:
            s = max(0.9 * sw, 16.0)
    vis = kp[HEAD_KP, 2] > KP_VIS
    if vis.sum() >= 2:
        # Side-on, shoulders look narrow; head keypoint spread (ear-ear or
        # nose-ear ~ half a head) keeps the crop from shrinking too far.
        p = kp[HEAD_KP][vis, :2]
        spread = float(np.max(np.linalg.norm(p[:, None] - p[None], axis=-1)))
        s = max(s, 2.2 * spread)
    cx, cy = (x1 + x2) / 2, y1 + s / 2
    if vis.sum() >= 2:
        hx, hy = kp[HEAD_KP][vis, 0].mean(), kp[HEAD_KP][vis, 1].mean()
        # From the high, top-down camera the pose model sometimes puts head
        # points on a raised hand or shoulder. Only trust them if they sit
        # inside the person box and in its upper half; else use top-of-box.
        if x1 <= hx <= x2 and y1 <= hy <= y1 + 0.5 * h:
            cx, cy = hx, hy
    # Extra 30% margin: walkway heads are ~15 px and keypoint centers jitter by
    # several px, so a tight crop often cut off part of the head.
    s *= 1.3
    return np.array([cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2]), s


def crop(img, b, pad=0.0):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = b
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = int(max(0, x1 - pw)), int(max(0, y1 - ph))
    x2, y2 = int(min(W, x2 + pw)), int(min(H, y2 + ph))
    return img[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


def pose_feat(box, kp, hb, s):
    """Keypoint layout relative to head box and person box; missing points -> 0
    plus a visibility flag, so 'ear disappears' also counts as change."""
    x1, y1, x2, y2 = box
    h = max(y2 - y1, 1.0)
    hc = (hb[:2] + hb[2:]) / 2
    f = []
    for i in HEAD_KP:
        v = float(kp[i, 2] > KP_VIS)
        f += [v * (kp[i, 0] - hc[0]) / s, v * (kp[i, 1] - hc[1]) / s, v]
    bc = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    for i in BODY_KP:
        v = float(kp[i, 2] > KP_VIS)
        f += [v * (kp[i, 0] - bc[0]) / h, v * (kp[i, 1] - bc[1]) / h, v]
    return np.array(f, dtype=np.float32)


def look_feat(head_img):
    g = cv2.cvtColor(head_img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (12, 12), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-6)


def panel(frame, box, hb, head_img, body_img):
    H = 220
    def fit(im, h):
        if im.size == 0:
            return np.zeros((h, h, 3), np.uint8)
        return cv2.resize(im, (max(1, int(im.shape[1] * h / im.shape[0])), h),
                          interpolation=cv2.INTER_CUBIC)
    head = fit(head_img, H)
    body = fit(body_img, H)
    # context: 3x the person's height around them, person + head boxes drawn
    x1, y1, x2, y2 = box
    side = max(3 * (y2 - y1), 260)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    ctx = frame.copy()
    cv2.rectangle(ctx, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
    cv2.rectangle(ctx, (int(hb[0]), int(hb[1])), (int(hb[2]), int(hb[3])), (255, 0, 255), 1)
    c, _ = crop(ctx, (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2))
    c = fit(c, H)
    gap = np.full((H, 6, 3), 255, np.uint8)
    return np.hstack([head, gap, body, gap, c])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, help="folder with tracks.npz + manifest.json")
    ap.add_argument("--tau", type=float, default=None,
                    help="min change to keep a new sample in a track; omit to only print the table")
    args = ap.parse_args()

    work = Path(args.work)
    man = json.loads((work / "manifest.json").read_text())
    d = np.load(work / "tracks.npz")
    rows, kpts = d["rows"], d["kpts"]
    fps = man["fps"]

    # Pass 1: features for every detection (needs head pixels -> read frames)
    order = np.lexsort((rows[:, 1], rows[:, 0]))
    rows, kpts = rows[order], kpts[order]
    need = {}
    for i, r in enumerate(rows):
        need.setdefault(int(r[0]), []).append(i)
    pf = [None] * len(rows)
    lf = [None] * len(rows)
    hbs = [None] * len(rows)
    cap = cv2.VideoCapture(man["video"])
    fi = -1
    targets = sorted(need)
    ti = 0
    while ti < len(targets):
        ok = cap.grab()
        if not ok:
            break
        fi += 1
        if fi != targets[ti]:
            continue
        _, frame = cap.retrieve()
        for i in need[fi]:
            box = rows[i, 2:6]
            hb, s = head_box(box, kpts[i])
            hi, _ = crop(frame, hb)
            hbs[i] = (hb, s)
            pf[i] = pose_feat(box, kpts[i], hb, s)
            lf[i] = look_feat(hi) if hi.size else np.zeros(144, np.float32)
        ti += 1
    cap.release()

    # Normalise distances by median consecutive change within a track
    by_track = {}
    for i, r in enumerate(rows):
        by_track.setdefault(int(r[1]), []).append(i)
    dp, dl = [], []
    for idx in by_track.values():
        for a, b in zip(idx[:-1], idx[1:]):
            dp.append(np.linalg.norm(pf[a] - pf[b]))
            dl.append(1 - float(lf[a] @ lf[b]))
    mp, ml = np.median(dp) + 1e-6, np.median(dl) + 1e-6

    def dist(a, b):
        return np.linalg.norm(pf[a] - pf[b]) / mp + (1 - float(lf[a] @ lf[b])) / ml

    def select(tau):
        keep = []
        for idx in by_track.values():
            kept = [idx[0]]
            for i in idx[1:]:
                if min(dist(i, k) for k in kept[-50:]) > tau:  # compare to recent kept
                    kept.append(i)
            keep += kept
        return sorted(keep)

    print(f"detections={len(rows)} tracks={len(by_track)}")
    print("tau  -> samples to label")
    for t in [1, 2, 3, 4, 6, 8, 12]:
        print(f"{t:>4} -> {len(select(t))}")
    if args.tau is None:
        return

    keep = select(args.tau)
    out = work / f"samples_tau{args.tau:g}"
    for sub in ("heads", "bodies", "panels"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    need = {}
    for i in keep:
        need.setdefault(int(rows[i, 0]), []).append(i)
    recs = []
    cap = cv2.VideoCapture(man["video"])
    fi, targets, ti = -1, sorted(need), 0
    while ti < len(targets):
        if not cap.grab():
            break
        fi += 1
        if fi != targets[ti]:
            continue
        _, frame = cap.retrieve()
        for i in need[fi]:
            r = rows[i]
            box = r[2:6]
            hb, s = hbs[i]
            sid = f"E{int(r[1]):04d}_{fi:05d}"
            hi, _ = crop(frame, hb)
            bi, _ = crop(frame, box, pad=0.08)
            cv2.imwrite(str(out / "heads" / f"{sid}.png"), hi)
            cv2.imwrite(str(out / "bodies" / f"{sid}.png"), bi)
            cv2.imwrite(str(out / "panels" / f"{sid}.jpg"), panel(frame, box, hb, hi, bi),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            recs.append({
                "sample_id": sid, "track_id": int(r[1]), "frame": fi,
                "time_s": round(fi / fps, 2),
                "x1": round(float(box[0]), 1), "y1": round(float(box[1]), 1),
                "x2": round(float(box[2]), 1), "y2": round(float(box[3]), 1),
                "det_score": round(float(r[6]), 3), "head_px": round(float(s), 1),
                "head_kp_visible": int((kpts[i][HEAD_KP, 2] > KP_VIS).sum()),
            })
        ti += 1
    cap.release()
    with open(out / "samples.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    (out / "samples.js").write_text("window.SAMPLES = " + json.dumps(recs) + ";")
    print("wrote", len(recs), "samples to", out)


if __name__ == "__main__":
    main()
