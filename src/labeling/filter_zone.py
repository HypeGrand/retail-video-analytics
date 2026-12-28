"""Make a labeling subset that keeps only samples whose foot point (bottom-center
of the person box) lies inside a given zone from configs/zones.json.
Used to label walkway people first ("looking at the store" only makes sense
outside the store)."""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True, help="samples_tau* folder")
    ap.add_argument("--zones", required=True)
    ap.add_argument("--video", default="entrance")
    ap.add_argument("--zone", default="E_WALKWAY")
    ap.add_argument("--tool", required=True, help="label_tool.html to copy")
    args = ap.parse_args()

    src = Path(args.samples)
    polys = [np.array(p, np.float32) for p in json.loads(Path(args.zones).read_text())[args.video][args.zone]]
    js = (src / "samples.js").read_text()
    recs = json.loads(js[js.index("["):js.rindex("]") + 1])

    def inside(r):
        pt = ((r["x1"] + r["x2"]) / 2, r["y2"])
        return any(cv2.pointPolygonTest(p, pt, False) >= 0 for p in polys)

    keep = [r for r in recs if inside(r)]
    dst = src.parent / f"{src.name}_{args.zone.lower()}"
    (dst / "panels").mkdir(parents=True, exist_ok=True)
    for r in keep:
        shutil.copy2(src / "panels" / f"{r['sample_id']}.jpg", dst / "panels")
    (dst / "samples.js").write_text("window.SAMPLES = " + json.dumps(keep) + ";")
    shutil.copy2(args.tool, dst / "label_tool.html")
    print(f"{len(keep)} of {len(recs)} samples in {args.zone} "
          f"({len({r['track_id'] for r in keep})} tracks) -> {dst}")


if __name__ == "__main__":
    main()
