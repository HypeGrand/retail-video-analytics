"""Distribution of continuous shelf-attention episodes (Task 2)
to choose the 'sustained interest' duration. No threshold is applied.

Episode = consecutive detections of one track attending the same shelf,
bridging gaps <= DROPOUT_S (same online debounce constant as Tasks 1 and 3:
detector/keypoint flicker inside ONE track, not ID merging).
Only shelves A-D are reported (the primary shelves); other
shelf polygons exist so attention to E-L is not wrongly given to A-D.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

DROPOUT_S = 0.5  # detector/keypoint flicker inside one track (same constant in Tasks 1-3), not tuned
DT = 0.1  # one detection = 3 frames at 30 fps


def episodes(F, shelves="ABCD"):
    out = []
    for tid, seq in F["tracks"].items():
        cur = None
        for row in seq:
            t, s = row[0], row[1]
            if cur and s == cur[1] and t - cur[3] <= DROPOUT_S + 1e-6:
                cur[3] = t
                continue
            if cur and cur[1] in shelves:
                out.append((int(tid), cur[1], cur[2], cur[3] + DT))
            cur = [int(tid), s, t, t] if s else None
        if cur and cur[1] in shelves:
            out.append((int(tid), cur[1], cur[2], cur[3] + DT))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    a = ap.parse_args()
    F = json.loads(Path(a.features).read_text())
    E = episodes(F)
    dur = np.array([e[3] - e[2] for e in E])
    print(f"episodes A-D: {len(E)} from {len({e[0] for e in E})} tracks")
    q = np.percentile(dur, [10, 25, 50, 75, 90])
    print(f"duration s: min {dur.min():.1f} p10 {q[0]:.1f} p25 {q[1]:.1f} median {q[2]:.1f} "
          f"mean {dur.mean():.1f} p75 {q[3]:.1f} p90 {q[4]:.1f} max {dur.max():.1f}")
    by = defaultdict(list)
    for e in E:
        by[e[1]].append(e[3] - e[2])
    for s in "ABCD":
        x = np.array(by[s]) if by[s] else np.array([0.0])
        print(f"  shelf {s}: n {len(by[s]):3d} median {np.median(x):.1f} max {x.max():.1f}")
    print("episodes >= T seconds (per shelf A/B/C/D):")
    for T in (0.5, 1, 1.5, 2, 3, 4, 5, 8):
        print(f"  >= {T:>3}: total {int((dur >= T).sum()):3d}  " +
              " ".join(f"{s}:{sum(d >= T for d in by[s])}" for s in "ABCD"))


if __name__ == "__main__":
    main()
