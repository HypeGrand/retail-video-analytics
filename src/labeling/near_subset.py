"""Subset of samples where the person is AT a shelf (wrist keypoint inside a
shelf polygon, or foot point within --near x box height of one: relative,
because perspective puts close people farther from the polygon in pixels), excluding samples
already in an existing subset. Ranked by person box height (closer to the
camera = clearer), at most --per-track per person, spaced >= --gap s apart.
Labels are never read. These are the candidate interactions, so accuracy on
this set is reported separately from the random set.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
from build_shelf_samples import shelf_polys  # noqa: E402


def load(p):
    js = Path(p).read_text()
    return json.loads(js[js.index("["):js.rindex("]") + 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--exclude", required=True)
    ap.add_argument("--zones", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--near", type=float, default=0.6)
    ap.add_argument("--per-track", type=int, default=10)
    ap.add_argument("--gap", type=float, default=1.5)
    a = ap.parse_args()

    pool = load(Path(a.pool) / "samples.js")
    done = {r["sample_id"] for r in load(Path(a.exclude) / "samples.js")}
    shelves = shelf_polys(a.zones)

    def wrist_in(r):
        for w in r.get("wrists") or []:
            if w and any(cv2.pointPolygonTest(p, (float(w[0]), float(w[1])), False) >= 0
                         for ps in shelves.values() for p in ps):
                return True
        return False

    cand = [r for r in pool if r["sample_id"] not in done
            and (wrist_in(r) or r["foot_dist_px"] >= -a.near * (r["y2"] - r["y1"]))]
    cand.sort(key=lambda r: -(r["y2"] - r["y1"]))
    out, per = [], {}
    for r in cand:
        mine = per.setdefault(r["track_id"], [])
        if len(mine) >= a.per_track or any(abs(r["time_s"] - t) < a.gap for t in mine):
            continue
        mine.append(r["time_s"])
        out.append(r)
        if len(out) >= a.n:
            break
    out.sort(key=lambda r: (r["frame"], r["track_id"]))

    dst = Path(a.pool).parent / f"{Path(a.pool).name}_near{len(out)}"
    (dst / "panels").mkdir(parents=True, exist_ok=True)
    for r in out:
        shutil.copy2(Path(a.pool) / "panels" / f"{r['sample_id']}.jpg", dst / "panels")
    (dst / "samples.js").write_text("window.SAMPLES = " + json.dumps(out) + ";")
    shutil.copy2(Path(a.pool) / "label_tool.html", dst / "label_tool.html")
    h = sorted(r["y2"] - r["y1"] for r in out)
    print(f"{len(cand)} candidates; {len(out)} picked, {len(per)} people, "
          f"box height median {h[len(h)//2]:.0f}px min {h[0]:.0f}px -> {dst}")


if __name__ == "__main__":
    main()
