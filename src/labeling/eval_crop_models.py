"""Zero-shot head-pose and CLIP models on head / body crops, scored against
manual labels (labels used ONLY for scoring).

Decision rules are fixed before scoring:
  WHENet, DMHead : toward = |yaw| < 90 deg (front half-circle = face
                   pointing toward the camera side, i.e. toward the store,
                   since the camera sits inside the store looking out).
  CLIP           : toward = the "facing the camera" prompt wins the
                   softmax over the fixed prompt set below.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).parent))
from compare_orientation import metrics  # noqa: E402

CLIP_PROMPTS = [
    "a photo of a person facing the camera",          # index 0 = toward
    "a photo of a person facing away from the camera",
    "a photo of a person seen from the side",
]


def head_pose(model_path, crops):
    """WHENet / DMHead '_prepost' ONNX: RGB 224x224, 0-255 float in,
    (yaw, roll, pitch) degrees out."""
    s = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    out, t0 = [], time.perf_counter()
    for im in crops:
        x = cv2.resize(im, (224, 224), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
        x = x.transpose(2, 0, 1)[None].astype(np.float32)
        out.append(np.ravel(s.run(None, {name: x})[0])[:3])
    return np.array(out), (time.perf_counter() - t0) / len(crops)


def clip_toward(model_dir, crops):
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(model_dir).eval()
    proc = CLIPProcessor.from_pretrained(model_dir)
    pred, t0 = [], time.perf_counter()
    with torch.no_grad():
        for k in range(0, len(crops), 32):
            imgs = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops[k:k + 32]]
            inp = proc(text=CLIP_PROMPTS, images=imgs, return_tensors="pt", padding=True)
            logits = model(**inp).logits_per_image
            pred += (logits.argmax(1) == 0).int().tolist()
    return np.array(pred), (time.perf_counter() - t0) / len(crops)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--samples-dir", required=True, help="has heads/ and bodies/")
    ap.add_argument("--whenet", required=True)
    ap.add_argument("--dmhead", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    labels = [r for r in csv.DictReader(
        l for l in open(a.labels, newline="", encoding="utf-8") if not l.startswith("#"))
        if not r.get("skip")]
    y = {t: np.array([r[f"{t}_label"] == "toward_store" for r in labels], int)
         for t in ("head", "body")}
    sd = Path(a.samples_dir)
    heads = [cv2.imread(str(sd / "heads" / f"{r['sample_id']}.png")) for r in labels]
    bodies = [cv2.imread(str(sd / "bodies" / f"{r['sample_id']}.png")) for r in labels]

    rep = {"n_samples": len(labels), "rules": {
        "WHENet/DMHead": "|yaw| < 90 deg", "CLIP prompts": CLIP_PROMPTS}, "models": {}}
    for name, path in (("WHENet", a.whenet), ("DMHead (6DRepNet+WHENet)", a.dmhead)):
        ang, spf = head_pose(path, heads)
        p = (np.abs(ang[:, 0]) < 90).astype(int)
        rep["models"][name] = {"head": metrics(y["head"], p), "body": metrics(y["body"], p),
                               "input": "head crop", "sec_per_sample": spf}
    ph, spf_h = clip_toward(a.clip, heads)
    pb, spf_b = clip_toward(a.clip, bodies)
    rep["models"]["CLIP ViT-B/32"] = {"head": metrics(y["head"], ph),
                                      "body": metrics(y["body"], pb),
                                      "input": "head crop / body crop",
                                      "sec_per_sample": (spf_h + spf_b) / 2}
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(f"{'model':26s} head_bal head_f1 body_bal body_f1 s/sample")
    for n, r in rep["models"].items():
        print(f"{n:26s} {r['head']['balanced_acc']:.2f}     {r['head']['f1']:.2f}    "
              f"{r['body']['balanced_acc']:.2f}     {r['body']['f1']:.2f}    {r['sec_per_sample']:.3f}")


if __name__ == "__main__":
    main()
