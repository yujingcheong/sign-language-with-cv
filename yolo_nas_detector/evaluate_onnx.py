"""Score the exported YOLO-NAS ONNX model on the ASL Letters test split (COCO mAP).

Dataset: Roboflow Universe "American Sign Language Letters" (david-lee-d0rhs), version 6,
exported in YOLOv5/YOLOv8 format (folders test/images and test/labels).

Usage:
    python yolo_nas_detector/evaluate_onnx.py --model models/yolo_nas_s_asl.onnx --data path/to/American-Sign-Language-Letters-6 --split test
Outputs results/yolonas_metrics.json, results/yolonas_per_class_ap50.png and results/yolonas_predictions.jpg
"""
import argparse, json, pathlib, sys, time
import cv2
import numpy as np
import onnxruntime as ort
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from onnx_webcam import LETTERS, detect, draw, letterbox  # noqa: E402


def detect_all(session, frame, score_thr=0.01, iou=0.7, max_det=300):
    """Evaluation-style decoding, matching super-gradients' PPYoloE post-processing:
    multi-label per box + per-class NMS (the webcam demo keeps only the top class per box)."""
    img, r = letterbox(frame)
    x = img.transpose(2, 0, 1)[None].astype(np.float32)          # raw 0-255 BGR, see onnx_webcam.py
    boxes, scores = session.run(None, {session.get_inputs()[0].name: x})
    boxes, scores = boxes[0] / r, scores[0]
    out = []
    for c in range(scores.shape[1]):
        m = scores[:, c] > score_thr
        if not m.any():
            continue
        b, sc = boxes[m], scores[m, c]
        xywh = [[float(v[0]), float(v[1]), float(v[2] - v[0]), float(v[3] - v[1])] for v in b]
        for i in np.array(cv2.dnn.NMSBoxes(xywh, sc.tolist(), score_thr, iou)).flatten():
            out.append((b[i], LETTERS[c], float(sc[i])))
    out.sort(key=lambda d: -d[2])
    return out[:max_det]

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/yolo_nas_s_asl.onnx")
ap.add_argument("--data", required=True)
ap.add_argument("--split", default="test")
ap.add_argument("--out", default="results")
args = ap.parse_args()

root = pathlib.Path(args.data) / args.split
imgs = sorted(p for p in (root / "images").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
out = pathlib.Path(args.out); out.mkdir(exist_ok=True)
sess = ort.InferenceSession(args.model, providers=ort.get_available_providers())

gt = {"images": [], "annotations": [], "categories": [{"id": i, "name": c} for i, c in enumerate(LETTERS)]}
dt, samples, times, top1_hits = [], [], [], []
aid = 1  # COCO ids start at 1 (pycocotools treats id 0 as "unmatched")
for iid, p in enumerate(imgs, start=1):
    img = cv2.imread(str(p)); h, w = img.shape[:2]
    gt["images"].append({"id": iid, "file_name": p.name, "width": w, "height": h})
    lab = root / "labels" / (p.stem + ".txt")
    for line in (lab.read_text().split("\n") if lab.exists() else []):
        if not line.strip():
            continue
        c, cx, cy, bw, bh = map(float, line.split()[:5])
        gt["annotations"].append({"id": aid, "image_id": iid, "category_id": int(c), "iscrowd": 0,
                                  "bbox": [(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h], "area": bw * w * bh * h})
        aid += 1
    t = time.time()
    dets = detect_all(sess, img)
    times.append(time.time() - t)
    top1_hits.append(bool(dets) and any(a["image_id"] == iid and LETTERS[a["category_id"]] == dets[0][1]
                                        for a in gt["annotations"]))
    for (x1, y1, x2, y2), letter, score in dets:
        dt.append({"image_id": iid, "category_id": LETTERS.index(letter), "score": score,
                   "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]})
    if len(samples) < 8:
        samples.append(draw(img.copy(), detect(sess, img, conf=0.4)[:1]))

coco_gt = COCO(); coco_gt.dataset = gt; coco_gt.createIndex()
coco_dt = coco_gt.loadRes(dt) if dt else COCO()
E = COCOeval(coco_gt, coco_dt, "bbox"); E.evaluate(); E.accumulate(); E.summarize()

# per-class AP@0.5 (only classes present in the split)
prec = E.eval["precision"][0, :, :, 0, 2]   # IoU=0.5, all recall, classes, area=all, maxDets=100
present = sorted({a["category_id"] for a in gt["annotations"]})
per_class = {LETTERS[k]: round(float(np.mean(prec[:, k][prec[:, k] > -1])), 4) for k in present}

metrics = {"split": args.split, "images": len(imgs), "instances": aid - 1,
           "mAP50": round(float(E.stats[1]), 4), "mAP50_95": round(float(E.stats[0]), 4),
           "recall_at_100": round(float(E.stats[8]), 4),
           "top1_letter_accuracy": round(float(np.mean(top1_hits)), 4),
           "mean_latency_ms": round(1000 * float(np.mean(times[1:] or times)), 1),
           "providers": sess.get_providers(), "per_class_AP50": per_class}
(out / "yolonas_metrics.json").write_text(json.dumps(metrics, indent=1))
print(json.dumps({k: v for k, v in metrics.items() if k != "per_class_AP50"}, indent=1))

# figures
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ks = list(per_class); vs = [per_class[k] for k in ks]
plt.figure(figsize=(10, 3.6)); plt.bar(ks, vs, color="#2a6fdb")
plt.axhline(metrics["mAP50"], color="#444", ls="--", lw=1, label=f"mAP@0.5 = {metrics['mAP50']:.3f}")
plt.ylim(0, 1.05); plt.ylabel("AP@0.5"); plt.title(f"YOLO-NAS-S per-letter AP@0.5 ({args.split} split, {len(imgs)} images)")
plt.legend(frameon=True, loc="lower right"); plt.tight_layout(); plt.savefig(out / "yolonas_per_class_ap50.png", dpi=130)
tiles = [cv2.resize(s, (320, 320)) for s in samples]
while len(tiles) % 4: tiles.append(np.full((320, 320, 3), 255, np.uint8))
grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
cv2.imwrite(str(out / "yolonas_predictions.jpg"), grid)
