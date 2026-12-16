"""Score models on the EXAM photos: unseen photos of the weak letters taken by the user (never trained on).

Metric: top-1 letter accuracy = is the single most confident detection the right letter? The true letter comes from the
folder / file name (own_<LETTER>_...). Prints per-letter accuracy, the wrong answers and writes a JSON report.

Usage: python compare_exam.py --exam asl_v3/exam_own --models v2=models/yolo_nas_s_asl.onnx v3=run_v3/yolo_nas_s_asl_v3.onnx --out exam_report.json
"""
import argparse, collections, json, pathlib, sys

import cv2
import onnxruntime as ort

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from onnx_webcam import detect  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--exam", required=True)
ap.add_argument("--models", nargs="+", required=True, help="name=path.onnx ...")
ap.add_argument("--out", default="exam_report.json")
args = ap.parse_args()

files = sorted(pathlib.Path(args.exam).glob("*.jpg"))
report = {}
for spec in args.models:
    name, path = spec.split("=", 1)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    hits, per, wrong = 0, collections.defaultdict(lambda: [0, 0]), []
    for f in files:
        true = f.name.split("_")[1]
        d = detect(sess, cv2.imread(str(f)), conf=0.05)
        pred, sc = (lambda t: (t[1], t[2]))(max(d, key=lambda x: x[2])) if d else (None, 0.0)
        per[true][1] += 1
        if pred == true:
            hits += 1
            per[true][0] += 1
        else:
            wrong.append({"file": f.name, "true": true, "pred": pred, "conf": round(sc, 2)})
    report[name] = {"top1": round(hits / max(1, len(files)), 4), "n": len(files),
                    "per_letter": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per.items())}, "wrong": wrong}
    print(f"\n{name}: top-1 {hits}/{len(files)} = {hits / max(1, len(files)):.1%}")
    print("  per letter:", report[name]["per_letter"])
    for w in wrong:
        print("  wrong:", w["file"], "true", w["true"], "-> pred", w["pred"], w["conf"])
json.dump(report, open(args.out, "w"), indent=1)
