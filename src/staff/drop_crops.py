"""Remove named crops (IDs from curated_sheet.py) from a staff DB.
Manual review step: crops whose identity is unclear or that show no head/body.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--db-dir", required=True)
ap.add_argument("--drop", required=True, help="comma list, e.g. H081,B031")
ap.add_argument("--out", required=True)
a = ap.parse_args()
z = np.load(Path(a.db_dir) / "staff_db.npz")
drop = {s.strip().upper() for s in a.drop.split(",") if s.strip()}
out = {}
for part, pre in (("head", "H"), ("body", "B")):
    n = len(z[f"{part}_track"])
    keep = [i for i in range(n) if f"{pre}{i + 1:03d}" not in drop]
    for f in ("emb", "track", "frame", "box"):
        out[f"{part}_{f}"] = z[f"{part}_{f}"][keep]
    print(part, n, "->", len(keep))
Path(a.out).mkdir(parents=True, exist_ok=True)
np.savez(Path(a.out) / "staff_db.npz", **out)
(Path(a.out) / "dropped.json").write_text(json.dumps({"source": a.db_dir, "dropped_by_user": sorted(drop)}, indent=1))
