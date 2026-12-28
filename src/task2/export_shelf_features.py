"""Task 2 features: which shelf is each person attending to, per detection.

Per detection of interior.mp4 (YOLO11m-pose tracks, every 3rd frame):
  - reflection filter: a detection whose foot point lies in I_EXCLUDE_MIRROR
    (the mirror/glass wall) is a reflection, not a customer -> skipped.
    Zone drawn once at camera setup, so it works on a live stream;
  - wrist shelf : a visible wrist inside a shelf polygon (hand at the shelf);
  - head shelf  : WHENet yaw -> image direction -> ray from the head centre;
                  the first shelf polygon it enters within REACH x body
                  height (eval_interior_direction.py; chosen on labels:
                  68% shelf accuracy, best zero-shot rule);
  - attended    = wrist shelf, else head shelf, else none.
                  No "nearest shelf" fallback here: standing near a shelf is
                  not attention (proximity alone scored ~chance, step 14).
Writes work/task2/features.json: per track the list of
  [time_s, attended, wrist_shelf, head_shelf, yaw, foot_x, foot_y, x1, y1, x2, y2].
No duration threshold is applied here; it is set in the explorer.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling"))
from build_samples import crop, head_box  # noqa: E402
from build_shelf_samples import shelf_polys  # noqa: E402
from compare_orientation import KP_VIS  # noqa: E402
from eval_interior_direction import REACH, cast, head_centre, whenet_direction  # noqa: E402

WRISTS = (9, 10)


def main():
    ap = argparse.ArgumentParser()
    for k in ("tracks", "video", "zones", "whenet", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    import onnxruntime as ort
    sess = ort.InferenceSession(a.whenet, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    shelves = shelf_polys(a.zones)
    mirror = [np.array(p, np.float32) for p in json.loads(Path(a.zones).read_text())["interior"]["I_EXCLUDE_MIRROR"]]
    inside = lambda polys, p: any(cv2.pointPolygonTest(q, (float(p[0]), float(p[1])), False) >= 0 for q in polys)
    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    by_f = defaultdict(list)
    for i, r in enumerate(rows):
        by_f[int(r[0])].append(i)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    out, n_mirror = defaultdict(list), 0
    f = -1
    for fr in sorted(by_f):
        while f < fr:
            ok, img = cap.read()
            f += 1
        for i in by_f[fr]:
            r, kp = rows[i], kpts[i]
            t = int(r[1])
            foot = ((r[2] + r[4]) / 2, r[5])
            if inside(mirror, foot) and not any(inside(ps, foot) for ps in shelves.values()):
                n_mirror += 1
                continue
            ws = None
            for j in WRISTS:
                if kp[j, 2] > KP_VIS:
                    ws = next((k for k, ps in shelves.items() if inside(ps, kp[j, :2])), None)
                    if ws:
                        break
            hb, _ = head_box(r[2:6], kp)
            hc, _ = crop(img, hb)
            yaw, hs = None, None
            if hc.size and min(hc.shape[:2]) >= 4:
                x = cv2.resize(hc, (224, 224), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
                yaw = float(np.ravel(sess.run(None, {inp: x.transpose(2, 0, 1)[None].astype(np.float32)})[0])[0])
                hs = cast(head_centre(r, kp), whenet_direction(yaw), REACH * (r[5] - r[3]), shelves)
            out[t].append([round(fr / fps, 2), ws or hs or "", ws or "", hs or "",
                           None if yaw is None else round(yaw, 1), round(float(foot[0])), round(float(foot[1])),
                           *[round(float(v)) for v in r[2:6]]])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"fps": fps, "mirror_skipped": n_mirror,
                                       "fields": ["t", "attended", "wrist", "head", "yaw", "fx", "fy", "x1", "y1", "x2", "y2"],
                                       "tracks": {str(k): v for k, v in out.items()}}))
    print("tracks", len(out), "| detections", sum(map(len, out.values())), "| mirror reflections skipped", n_mirror)


if __name__ == "__main__":
    main()
