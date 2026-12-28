# Retail Video Analytics

A CPU-only computer vision pipeline that turns retail CCTV footage into behaviour metrics.

## What it measures

| Question | Result on the sample clips |
|---|---|
| How many passers-by show interest in the store, and do they enter? | 44 interested: 11 entered, 33 passed by |
| Which shelves hold customers' attention? | A 4 · B 4 · C 0 · D 1 interest events |
| How often do staff engage customers? | 14 interaction sessions, 1 staff member |

Result files are in [`results/`](results/).

## How it works

1. **Detection and tracking:** YOLO11m-pose + ByteTrack at 10 fps.
2. **Store interest:** a person facing the store (nose and both eyes visible) for at least 1.7 s, or entering it.
3. **Shelf interest:** a wrist inside the shelf zone, or a WHENet head-yaw ray hitting it, for at least 4 s within 1.5 body heights.
4. **Staff recognition:** DINOv2-small embeddings of head and body crops, matched against a small staff gallery. No training needed.
5. **Interaction:** staff and customer within 1.3 body heights, facing each other, for at least 1 s.

Distances are in body heights, so one rule works near and far from the camera. Thresholds are in [`configs/`](configs/), each with its reason.

## Model choices

Compared on hand-labelled samples from the same footage.

| Need | Chosen | Compared with |
|---|---|---|
| People and keypoints | YOLO11m-pose (balanced accuracy of head direction 0.76) | n 0.64, s 0.66, l 0.76 |
| Facing the store | Keypoint rule (0.66) | WHENet 0.61, DMHead 0.60, CLIP 0.58 |
| Which shelf | WHENet head yaw (68% on 94 samples) | keypoint ray 65%, nearest shelf 44% |
| Staff vs customer | DINOv2 ViT-S/14 (leave-one-out AUC head 0.97, body 0.97; leave-one-track-out 0.95, 0.98) | OSNet 0.96/0.97, CLIP 0.91/0.76 |

## Run

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
sh scripts/download_models.sh
# put entrance.mp4 and interior.mp4 in raw_videos/
python run_pipeline.py
```

The raw footage and the staff gallery are not included. To run on your own videos, draw zones with `src/zones/zone_editor.html` and build a staff gallery with `src/staff/staff_db.py`.

## Limitations

- A visible face does not prove someone is looking at the store, so interest is over-counted.
- A manual check of shelf events gives about A 2, B 2–3, C 0, D 1. Causes: ID switches and 2D overlap.
- Staff recognition is appearance-based; a new staff member must be enrolled once.
- Staff accuracy (18/18 found, 0 false) is in-sample and therefore optimistic.

A real deployment needs a CCTV privacy review (for example PDPA or GDPR).

## Demo

The camera image is deliberately softened so that no one can be recognised. Boxes, counters and head-direction arrows come from the pipeline.

- [Entrance camera](demo/entrance.mp4): outside interest and staff interactions
- [Interior camera](demo/interior.mp4): shelf interest
