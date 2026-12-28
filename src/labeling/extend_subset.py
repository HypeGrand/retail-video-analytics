"""Extend an evaluation subset with N more samples, never looking at labels.

Existing samples stay first (same sample_ids, so labels saved in the tool
carry over). New samples: one per person not yet in the subset, drawn in
proportion to each nearest-shelf group of the full pool; if people run out,
extra samples come from people already in, choosing the frame farthest in
time from that person's existing samples. Fixed seed.
"""
import argparse
import json
import random
import shutil
from pathlib import Path


def load(p):
    js = Path(p).read_text()
    return json.loads(js[js.index("["):js.rindex("]") + 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="full samples folder")
    ap.add_argument("--base", required=True, help="existing subset folder")
    ap.add_argument("--add", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    pool, base = load(Path(a.pool) / "samples.js"), load(Path(a.base) / "samples.js")
    have = {r["sample_id"] for r in base}
    in_tracks = {r["track_id"] for r in base}
    rng = random.Random(a.seed)

    # one random sample per new person, grouped by nearest shelf
    new_people = {}
    for r in pool:
        if r["track_id"] not in in_tracks:
            new_people.setdefault(r["track_id"], []).append(r)
    cand = {}
    for v in new_people.values():
        r = rng.choice(v)
        cand.setdefault(r["nearest_shelf"], []).append(r)
    for v in cand.values():
        rng.shuffle(v)
    share = {}
    for r in pool:
        share[r["nearest_shelf"]] = share.get(r["nearest_shelf"], 0) + 1
    added = []
    while len(added) < a.add and any(cand.values()):
        # pick the shelf most under-represented vs its share of the pool
        cur = {}
        for r in base + added:
            cur[r["nearest_shelf"]] = cur.get(r["nearest_shelf"], 0) + 1
        n = len(base) + len(added) + 1
        g = max((k for k in cand if cand[k]),
                key=lambda k: share[k] / len(pool) - cur.get(k, 0) / n)
        added.append(cand[g].pop())

    # top up from people already included: frame farthest in time
    chosen = base + added
    while len(added) < a.add:
        best, gap = None, -1
        for r in pool:
            if r["sample_id"] in have or r in added:
                continue
            ts = [c["time_s"] for c in chosen if c["track_id"] == r["track_id"]]
            d = min(abs(r["time_s"] - t) for t in ts) if ts else 1e9
            if d > gap:
                best, gap = r, d
        if best is None:
            break
        added.append(best)
        chosen.append(best)

    out = base + added
    dst = Path(a.base).parent / f"{Path(a.pool).name}_eval{len(out)}"
    (dst / "panels").mkdir(parents=True, exist_ok=True)
    for r in out:
        shutil.copy2(Path(a.pool) / "panels" / f"{r['sample_id']}.jpg", dst / "panels")
    (dst / "samples.js").write_text("window.SAMPLES = " + json.dumps(out) + ";")
    shutil.copy2(Path(a.pool) / "label_tool.html", dst / "label_tool.html")
    print(f"{len(base)} kept + {len(added)} added = {len(out)} samples, "
          f"{len({r['track_id'] for r in out})} people -> {dst}")


if __name__ == "__main__":
    main()
