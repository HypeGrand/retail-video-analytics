"""Label-free cut-off for staff-only retrieval, derived from the references.

For each reference track r: mean over r's crops of the max cosine
similarity to the staff references of the OTHER reference tracks, i.e.
how similar one known staff instance looks to the others. Cut-off = the
minimum over reference tracks. Track rule: staff if score >= cut-off AND
the track enters E_STORE. Fixed before scoring; labels only score it.
"""
import argparse, csv, json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from compare_orientation import metrics  # noqa: E402
from eval_staff_retrieval import crop, embed  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("refs", "labels", "tracks", "video", "clip", "zones", "scores", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
refs = [r for r in json.loads(Path(a.refs).read_text())["refs"] if r["role"] == "staff"]
cap = cv2.VideoCapture(a.video); imgs, rt = [], []
for r in sorted(refs, key=lambda r: r["frame"]):
    cap.set(cv2.CAP_PROP_POS_FRAMES, r["frame"]); ok, img = cap.read()
    c = crop(img, r["box"])
    if c is not None:
        imgs.append(c); rt.append(r["track_id"])
from transformers import CLIPModel, CLIPProcessor
model = CLIPModel.from_pretrained(a.clip).eval(); proc = CLIPProcessor.from_pretrained(a.clip)
E = embed(model, proc, imgs); rt = np.array(rt); S = E @ E.T
per_ref = {int(t): float(S[rt == t][:, rt != t].max(1).mean()) for t in np.unique(rt)}
thr = min(per_ref.values())

rows = np.load(a.tracks)["rows"]
store = [np.array(p, np.float32) for p in json.loads(Path(a.zones).read_text())["entrance"]["E_STORE"]]
def entered(t):
    return any(any(cv2.pointPolygonTest(p, (float((r[2] + r[4]) / 2), float(r[5])), False) >= 0 for p in store)
               for r in rows[rows[:, 1] == t])
lab = {int(r["track_id"]): r["label"] for r in csv.DictReader(open(a.labels, newline=""))}
sc = {int(t): v["score"] for t, v in json.loads(Path(a.scores).read_text())["per_track"].items()}
per = {}
for t, s in sc.items():
    ins = entered(t)
    per[t] = {"label": lab.get(t, "unlabeled"), "score": s, "in_store": ins,
              "pred": "staff" if s >= thr and ins else "customer", "pred_no_store": "staff" if s >= thr else "customer"}
ev = [t for t in per if lab.get(t) in ("staff", "customer")]
y = np.array([lab[t] == "staff" for t in ev], int)
rep = {"ref_cross_similarity": per_ref, "threshold": round(thr, 4), "variants": {}}
print("ref cross-track similarity:", {k: round(v, 4) for k, v in per_ref.items()}, "-> cut-off", round(thr, 4))
print(f"{'variant':26s} acc   bal   prec  rec   f1    tp fp fn")
for name, key in (("ref cut-off", "pred_no_store"), ("ref cut-off + store", "pred")):
    m = metrics(y, np.array([per[t][key] == "staff" for t in ev], int)); rep["variants"][name] = m
    print(f"{name:26s} {m['accuracy']:.2f}  {m['balanced_acc']:.2f}  {m['precision']:.2f}  {m['recall']:.2f}  "
          f"{m['f1']:.2f}  {m['tp']:2d} {m['fp']:2d} {m['fn']:2d}")
rep["per_track"] = per
Path(a.out).write_text(json.dumps(rep, indent=1))
