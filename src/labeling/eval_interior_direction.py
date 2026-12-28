"""Interior: which shelf is a person facing? M1 (keypoints) vs WHENet (yaw).
Labels are used ONLY for scoring. All rules below were fixed before scoring.

Both methods produce a facing direction in the image, then cast a ray from
the head centre; the first shelf polygon the ray enters within REACH x the
person's box height is the predicted shelf ("attending"); no hit = not
attending.

  M1     : direction = normal to the shoulder line (COCO 5->6). Its sign
           comes from the same keypoint rules as entrance: face visible
           (nose + both eyes) or left shoulder on image right => facing the
           camera => normal points down the image; otherwise up.
           Shoulders missing => no direction (predict not attending).
  WHENet : yaw from the head crop; image direction (dx, dy) =
           (-sin yaw, cos yaw), following the axis convention of the
           PINTO WHENet/DMHead demo (yaw 0 = facing camera = down the image).

REACH = 1.0 (one body height): fixed a priori as a near-field look distance.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_shelf_samples import shelf_polys  # noqa: E402
from compare_orientation import (KP_VIS, LSH, RSH, metrics, rule_body,  # noqa: E402
                                 rule_head)

REACH = 1.0  # head-ray length = 1 body height: arm reach / near-field look distance, fixed a priori
HEAD_KP = [0, 1, 2, 3, 4]


def head_centre(row, kp):
    vis = [j for j in HEAD_KP if kp[j, 2] > KP_VIS]
    if vis:
        return kp[vis, :2].mean(0)
    x1, y1, x2, y2 = row[2:6]
    return np.array([(x1 + x2) / 2, y1 + 0.1 * (y2 - y1)])


def m1_direction(kp):
    if kp[LSH, 2] <= KP_VIS or kp[RSH, 2] <= KP_VIS:
        return None
    v = kp[RSH, :2] - kp[LSH, :2]
    n = np.array([-v[1], v[0]], dtype=float)
    if np.linalg.norm(n) < 1e-6:
        return None
    n /= np.linalg.norm(n)
    facing_cam = rule_head(kp) or rule_body(kp)
    if (n[1] > 0) != bool(facing_cam):
        n = -n
    return n


def whenet_direction(yaw_deg):
    y = np.radians(yaw_deg)
    return np.array([-np.sin(y), np.cos(y)])


def cast(origin, d, length, shelves, step=3.0):
    if d is None:
        return None
    for t in np.arange(step, length + step, step):
        p = (float(origin[0] + d[0] * t), float(origin[1] + d[1] * t))
        for k, ps in shelves.items():
            if any(cv2.pointPolygonTest(q, p, False) >= 0 for q in ps):
                return k
    return None


def whenet_yaws(model, heads_dir, ids):
    import onnxruntime as ort
    s = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    out = {}
    for sid in ids:
        im = cv2.imread(str(Path(heads_dir) / f"{sid}.png"))
        x = cv2.resize(im, (224, 224), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
        out[sid] = float(np.ravel(s.run(None, {name: x.transpose(2, 0, 1)[None].astype(np.float32)})[0])[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True, help="name=path")
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--heads", required=True)
    ap.add_argument("--zones", required=True)
    ap.add_argument("--whenet", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    idx = {(int(r[1]), int(r[0])): i for i, r in enumerate(rows)}
    shelves = shelf_polys(a.zones)

    sets = {}
    for spec in a.labels:
        name, path = spec.split("=", 1)
        sets[name] = [r for r in csv.DictReader(
            l for l in open(path, newline="", encoding="utf-8") if not l.startswith("#"))
            if not r["skip"] and r["interaction"] in ("touch_or_take", "looking_only", "not_engaged")]
    yaws = whenet_yaws(a.whenet, a.heads, {r["sample_id"] for v in sets.values() for r in v})

    rep = {"rules": {"reach_x_box_height": REACH, "M1": "shoulder normal, sign from face/shoulder rules",
                     "WHENet": "(-sin yaw, cos yaw)"}, "sets": {}}
    for name, labs in sets.items():
        res = {}
        for meth in ("M1", "WHENet"):
            y_att, p_att, hit, n_sh = [], [], 0, 0
            for r in labs:
                i = idx[(int(r["track_id"]), int(r["frame"]))]
                row, kp = rows[i], kpts[i]
                h = row[5] - row[3]
                dvec = m1_direction(kp) if meth == "M1" else whenet_direction(yaws[r["sample_id"]])
                shelf = cast(head_centre(row, kp), dvec, REACH * h, shelves)
                y_att.append(int(r["interaction"] != "not_engaged"))
                p_att.append(int(shelf is not None))
                if r["interaction"] != "not_engaged" and r["shelf"] not in ("", "none"):
                    n_sh += 1
                    hit += int(shelf == r["shelf"])
            res[meth] = {"attending": metrics(np.array(y_att), np.array(p_att)),
                         "shelf_accuracy": hit / n_sh if n_sh else None, "shelf_n": n_sh}
        rep["sets"][name] = dict(n=len(labs), **res)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    for name, r in rep["sets"].items():
        print(f"\n[{name}] n={r['n']}")
        for meth in ("M1", "WHENet"):
            m = r[meth]["attending"]
            print(f"  {meth:7s} attending acc {m['accuracy']:.2f} bal {m['balanced_acc']:.2f} "
                  f"prec {m['precision']:.2f} rec {m['recall']:.2f} f1 {m['f1']:.2f} | "
                  f"shelf acc {r[meth]['shelf_accuracy']:.2f} (n={r[meth]['shelf_n']})")


if __name__ == "__main__":
    main()
