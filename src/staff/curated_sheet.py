"""Contact sheet of the curated staff gallery with a unique ID per crop
(H001.. head, B001.. body), so unclear crops can be named and taken out.
Writes curated_head_ids.jpg, curated_body_ids.jpg and crop_ids.json
(id -> track, frame) next to the curated staff_db.npz.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--db-dir", required=True)
ap.add_argument("--crops", required=True)
a = ap.parse_args()
z = np.load(Path(a.db_dir) / "staff_db.npz")
ids = {}
for part, pre in (("head", "H"), ("body", "B")):
    tiles = []
    for n, (t, f) in enumerate(zip(z[f"{part}_track"], z[f"{part}_frame"]), 1):
        cid = f"{pre}{n:03d}"
        ids[cid] = {"track": int(t), "frame": int(f)}
        im = cv2.imread(str(Path(a.crops) / f"{pre}_{int(t):04d}_{int(f):05d}.jpg"))
        im = cv2.resize(im, (120, 120 if part == "head" else 160))
        im = cv2.copyMakeBorder(im, 22, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(im, cid, (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 200), 2)
        cv2.putText(im, f"t{int(t)}", (72, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1)
        tiles.append(cv2.copyMakeBorder(im, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    cols = 12
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % cols)
    sheet = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
    cv2.imwrite(str(Path(a.db_dir) / f"curated_{part}_ids.jpg"), sheet)
(Path(a.db_dir) / "crop_ids.json").write_text(json.dumps(ids, indent=1))
print(len(ids), "crops")
