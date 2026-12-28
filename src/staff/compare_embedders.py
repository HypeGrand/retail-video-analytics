"""Compare staff-DB embedders: separation (AUC, threshold-free) and CPU runtime.

AUC uses staff_labels.csv only for scoring. Runtime: mean over repeated
calls on real-sized random crops (head 96x96, body 70x150) after warm-up,
batch 1 (one crop at a time, as in streaming) and batch 32.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embedders import make  # noqa: E402

MODELS = {"clip": ("work/staff_db_all", "models/clip-vit-base-patch32"),
          "osnet": ("work/staff_db_all_osnet", "models/osnet/osnet_ain_x1_0_msmt17_sd.pt"),
          "dinov2": ("work/staff_db_all_dinov2", "models/dinov2-small")}


def auc(y, s):
    p, n = s[y == 1], s[y == 0]
    return float(((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n)))


def bench(emb, bs, reps):
    rng = np.random.default_rng(0)
    crops = [rng.integers(0, 255, (150, 70, 3), dtype=np.uint8) for _ in range(bs)]
    emb(crops)
    t = time.perf_counter()
    for _ in range(reps):
        emb(crops)
    return (time.perf_counter() - t) / (reps * bs) * 1000


rep = {}
for name, (folder, w) in MODELS.items():
    P = json.loads(Path(folder, "scores.json").read_text())["people"]
    r = {}
    for part in ("head", "body"):
        q = [p for p in P if p["label"] in ("staff", "customer") and p[part] is not None]
        y = np.array([p["label"] == "staff" for p in q], int)
        s = np.array([p[part] for p in q])
        r[f"auc_{part}"] = round(auc(y, s), 3)
        r[f"{part}_staff_median"] = round(float(np.median(s[y == 1])), 3)
        r[f"{part}_cust_median"] = round(float(np.median(s[y == 0])), 3)
    emb = make(name, w)
    r["ms_per_crop_b1"] = round(bench(emb, 1, 20), 1)
    r["ms_per_crop_b32"] = round(bench(emb, 32, 3), 1)
    rep[name] = r
    print(name, r, flush=True)
Path("work/eval/staff_embedder_compare.json").write_text(json.dumps(rep, indent=1))
