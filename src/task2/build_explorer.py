"""Task 2 threshold explorer (to choose radius / duration).

Precomputes the shelf events for a grid of
  head-ray length (reach, body heights) x near-shelf radius (body heights)
  x minimum attention time (s)
from the cached attention features (WHENet yaw is stored, so the head ray is
re-cast without re-running any model). Writes data.js + one thumbnail per
event (plain frame at the moment it is counted) plus its geometry; the page
draws the near-shelf radius band, foot point and head ray for the chosen
setting. No labels are used.
"""
import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling"))
from build_shelf_samples import shelf_polys  # noqa: E402
from count_events import SHELVES, stays  # noqa: E402
from eval_interior_direction import cast, head_centre, whenet_direction  # noqa: E402

REACHES = [1.0, 1.5, 2.0]
NEARS = [x / 2 for x in range(2, 21)]  # 1.0 .. 10.0 body heights 
TS = [x / 2 for x in range(1, 21)]  # 0.5 .. 10 s


def recast(F0, rows, kpts, idx, sh, reach):
    F = copy.deepcopy(F0)
    for tid, seq in F["tracks"].items():
        for x in seq:
            if x[4] is None or x[2]:
                continue
            i = idx.get((int(round(x[0] * F["fps"])), int(tid)))
            if i is None:
                continue
            r = rows[i]
            hs = cast(head_centre(r, kpts[i]), whenet_direction(x[4]), reach * (r[5] - r[3]), sh)
            x[1] = x[3] = hs or ""
    return F


def main():
    ap = argparse.ArgumentParser()
    for k in ("features", "tracks", "video", "rules", "zones", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    F0 = json.loads(Path(a.features).read_text())
    R0 = json.loads(Path(a.rules).read_text())
    d = np.load(a.tracks)
    rows, kpts = d["rows"], d["kpts"]
    idx = {(int(r[0]), int(r[1])): i for i, r in enumerate(rows)}
    sh = shelf_polys(a.zones)
    out = Path(a.out)
    (out / "thumbs").mkdir(parents=True, exist_ok=True)
    grid, need = {}, {}
    for reach in REACHES:
        F = recast(F0, rows, kpts, idx, sh, reach)
        for near in NEARS:
            for T in TS:
                R = copy.deepcopy(R0)
                R["episode_end"]["near_body_heights"], R["min_interest_s"] = near, T
                st = stays(F, R, a.zones)
                ev = [x for x in st if x["label"] == "interested"]
                lk = {s: sum(x["shelf"] == s and x["label"] == "looker" for x in st) for s in SHELVES}
                L = []
                for e in ev:
                    key = f"{e['track_id']}_{e['shelf']}_{int(round(e['counted_at_s'] * 10))}"
                    need[key] = (e["track_id"], e["shelf"], e["counted_at_s"])
                    L.append([e["track_id"], e["shelf"], e["start_s"], e["end_s"], e["attended_s"], e["counted_at_s"], key])
                grid[f"{reach:g}|{near:g}|{T:g}"] = {"ev": L, "lk": lk}  # same text as JS String(number)
        print("reach", reach, "done")
    # thumbnails: plain frames; the page draws the radius, box and head ray
    # on a canvas so they follow the chosen setting
    fps = F0["fps"]
    cap = cv2.VideoCapture(a.video)
    W, H = int(cap.get(3)), int(cap.get(4))
    TW = 960
    sc = TW / W
    geo = {}
    for key, (tid, s, t) in sorted(need.items(), key=lambda kv: kv[1][2]):
        f = int(round(t * fps))
        f -= f % 3  # detections every 3rd frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        cv2.imwrite(str(out / "thumbs" / f"{key}.jpg"), cv2.resize(img, (TW, int(H * sc))), [cv2.IMWRITE_JPEG_QUALITY, 82])
        i = idx.get((f, tid))
        if i is None:
            continue
        r = rows[i]
        hc = head_centre(r, kpts[i])
        yaw = min(F0["tracks"][str(tid)], key=lambda x: abs(x[0] - f / fps))[4]
        geo[key] = {"box": [round(float(v) * sc, 1) for v in r[2:6]],
                    "head": [round(float(hc[0]) * sc, 1), round(float(hc[1]) * sc, 1)], "yaw": yaw}
    shelves = {k: [[[round(float(x) * sc, 1), round(float(y) * sc, 1)] for x, y in p] for p in v]
               for k, v in sh.items() if k in SHELVES}
    cur = {"reach": 1.0, "near": R0["episode_end"]["near_body_heights"], "T": R0["min_interest_s"]}
    (out / "data.js").write_text("const DATA=" + json.dumps({"reaches": REACHES, "nears": NEARS, "ts": TS,
                                                            "current": cur, "grid": grid,
                                                            "geo": geo, "shelves": shelves}) + ";")
    shutil.copy(Path(__file__).with_name("interest_explorer.html"), out / "index.html")
    print("events thumbs", len(need), "->", out)


if __name__ == "__main__":
    main()
