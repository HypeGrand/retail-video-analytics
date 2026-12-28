"""Draw configs/zones.json on a frame of each video so zones can be reviewed.
Shared shelf areas (inside 2+ approach zones) are shaded on the interior view.
Optionally overlays tracked foot points as evidence of where people walk."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

COLORS = {
    "WALKWAY": (0, 200, 255), "EXCLUDE": (80, 80, 80), "STORE": (0, 200, 0),
    "SEATING": (255, 120, 0), "COUNTER": (255, 0, 255), "SHELF": (0, 0, 255),
    "APPROACH": (0, 255, 255),
}


def color(name):
    for k, c in COLORS.items():
        if k in name:
            return c
    return (255, 255, 255)


def frame_at(video, t):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    assert ok
    return f


def draw(f, zones, footpoints=None):
    over = f.copy()
    # Paint lowest layer first so higher layers (e.g. shelves over exclusions)
    # end up on top, matching _layer_order (first = top).
    order = zones.get("_layer_order", [k for k in zones if not k.startswith("_")])
    for name in reversed(order):
        z = zones.get(name)
        if z is None or isinstance(z, dict):
            continue
        for poly in z:
            cv2.fillPoly(over, [np.array(poly, np.int32)], color(name))
    out = cv2.addWeighted(over, 0.25, f, 0.75, 0)
    if footpoints is not None:
        for x, y in footpoints:
            cv2.circle(out, (int(x), int(y)), 1, (0, 0, 255), -1)
    for name, z in zones.items():
        if name.startswith("_"):
            continue
        if isinstance(z, dict):  # boundary polyline
            p = np.array(z["points"], np.int32)
            cv2.polylines(out, [p], False, (0, 0, 255), 3)
            cv2.putText(out, name, tuple(p[0] + [0, -8]), 0, 0.55, (0, 0, 255), 2)
            continue
        for poly in z:
            p = np.array(poly, np.int32)
            cv2.polylines(out, [p], True, color(name), 2)
            c = p.mean(0).astype(int)
            cv2.putText(out, name, (int(c[0]) - 40, int(c[1])), 0, 0.45, (0, 0, 0), 3)
            cv2.putText(out, name, (int(c[0]) - 40, int(c[1])), 0, 0.45, (255, 255, 255), 1)
    return out


def shared_mask(shape, zones):
    acc = np.zeros(shape[:2], np.uint8)
    for name, z in zones.items():
        if name.startswith("I_APPROACH"):
            m = np.zeros(shape[:2], np.uint8)
            cv2.fillPoly(m, [np.array(p, np.int32) for p in z], 1)
            acc += m
    return acc >= 2


def main():
    root = Path(sys.argv[1])
    cfg = json.loads((root / "configs/zones.json").read_text())
    out = root / "work/zones"
    out.mkdir(parents=True, exist_ok=True)

    f = frame_at(str(root / "raw_videos/entrance.mp4"), 10)
    fp = None
    tr = root / "work/labeling/entrance/tracks.npz"
    if tr.exists():
        r = np.load(tr)["rows"]
        fp = np.stack([(r[:, 2] + r[:, 4]) / 2, r[:, 5]], 1)
    cv2.imwrite(str(out / "zones_entrance.jpg"), draw(f, cfg["entrance"]))
    if fp is not None:
        cv2.imwrite(str(out / "zones_entrance_footpoints.jpg"), draw(f, cfg["entrance"], fp))

    f = frame_at(str(root / "raw_videos/interior.mp4"), 200)
    img = draw(f, cfg["interior"])
    m = shared_mask(f.shape, cfg["interior"])
    img[m] = (0.5 * img[m] + 0.5 * np.array([255, 0, 180])).astype(np.uint8)
    cv2.imwrite(str(out / "zones_interior.jpg"), img)
    print("wrote", out)


if __name__ == "__main__":
    main()
