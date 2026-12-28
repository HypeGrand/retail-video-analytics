"""Image embedders for the staff database. Each returns L2-normalised
float32 vectors for a list of RGB uint8 crops.

  clip   : CLIP ViT-B/32 image encoder (512-d), general image-text model
  dinov2 : DINOv2 ViT-S/14 CLS token (384-d), self-supervised visual features;
           crops resized to 224x224 (no centre crop, so nothing is cut off)
  osnet  : OSNet-AIN x1.0 trained on MSMT17 person re-identification (512-d);
           crops resized to 256x128 (h x w), ImageNet normalisation
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _norm(x):
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def _batched(fn, imgs, bs=32):
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), bs):
            out.append(fn(imgs[i:i + bs]))
    return _norm(np.concatenate(out)) if out else np.zeros((0, 1), np.float32)


def make(name, path):
    if name == "clip":
        from transformers import CLIPModel, CLIPProcessor
        m = CLIPModel.from_pretrained(path).eval()
        p = CLIPProcessor.from_pretrained(path)

        def f(b):
            o = m.get_image_features(**p(images=b, return_tensors="pt"))
            o = o if torch.is_tensor(o) else o.pooler_output
            return o.numpy()
    elif name == "dinov2":
        from transformers import AutoModel
        m = AutoModel.from_pretrained(path).eval()

        def f(b):
            x = np.stack([(cv2.resize(c, (224, 224)).astype(np.float32) / 255 - MEAN) / STD for c in b])
            return m(pixel_values=torch.from_numpy(x).permute(0, 3, 1, 2)).last_hidden_state[:, 0].numpy()
    elif name == "osnet":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from osnet_ain import osnet_ain_x1_0
        m = osnet_ain_x1_0(num_classes=1, pretrained=False, loss="softmax")
        sd = torch.load(path, map_location="cpu")
        sd = sd.get("state_dict", sd)
        sd = {k.replace("module.", ""): v for k, v in sd.items() if not k.replace("module.", "").startswith("classifier")}
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not [k for k in missing if not k.startswith("classifier")], missing
        m.eval()

        def f(b):
            x = np.stack([(cv2.resize(c, (128, 256)).astype(np.float32) / 255 - MEAN) / STD for c in b])
            return m(torch.from_numpy(x).permute(0, 3, 1, 2)).numpy()
    else:
        raise ValueError(name)
    return lambda imgs: _batched(f, imgs)
