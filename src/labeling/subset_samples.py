"""Make a smaller evaluation subset of a labeling folder.

Selection never looks at labels: the first `--keep-first` samples (already
labeled in the tool, which walks samples in order) are kept, then at most
one random sample per not-yet-covered track is added, spread over the
nearest shelf (round-robin) so every shelf is represented. Fixed seed for
reproducibility. ~100 samples gives a 95% interval of about +/-10 points on
an accuracy estimate.
"""
import argparse
import json
import random
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--keep-first", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--group-key", default="nearest_shelf")
    a = ap.parse_args()

    src = Path(a.samples)
    js = (src / "samples.js").read_text()
    recs = json.loads(js[js.index("["):js.rindex("]") + 1])
    keep = recs[:a.keep_first]
    used_tracks = {r["track_id"] for r in keep}

    rng = random.Random(a.seed)
    by_track = {}
    for r in recs[a.keep_first:]:
        if r["track_id"] not in used_tracks:
            by_track.setdefault(r["track_id"], []).append(r)
    picks = [rng.choice(v) for v in by_track.values()]
    groups = {}
    for r in picks:
        groups.setdefault(r.get(a.group_key, "all"), []).append(r)
    for g in groups.values():
        rng.shuffle(g)
    order = sorted(groups)
    while len(keep) < a.n and any(groups.values()):
        for g in order:
            if groups[g] and len(keep) < a.n:
                keep.append(groups[g].pop())

    dst = src.parent / f"{src.name}_eval{a.n}"
    (dst / "panels").mkdir(parents=True, exist_ok=True)
    for r in keep:
        shutil.copy2(src / "panels" / f"{r['sample_id']}.jpg", dst / "panels")
    (dst / "samples.js").write_text("window.SAMPLES = " + json.dumps(keep) + ";")
    shutil.copy2(src / "label_tool.html", dst / "label_tool.html")
    print(f"{len(keep)} samples, {len({r['track_id'] for r in keep})} tracks -> {dst}")


if __name__ == "__main__":
    main()
