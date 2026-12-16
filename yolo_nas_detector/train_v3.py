"""Third-round fine-tuning of the ASL YOLO-NAS-S detector (same architecture, same 640x640 input, same size and speed).

Continues from the v2 checkpoint on the ORIGINAL train split PLUS the user's own photos of the weak letters
(built by build_own_dataset.py). Same recipe as train_v2.py with a lower learning rate (we are already at 0.90 mAP),
a slightly stronger tilt augmentation (+-15 degrees; v2 used +-10.42) and shorter schedules.

Model selection uses the VALIDATION split only (original valid + own valid photos); v2 is a candidate too, so a worse
model is never shipped. The original TEST split and the own EXAM photos are never touched here.

Usage:
  python train_v3.py --data /content/asl_v3 --ckpt models/yolo_nas_s_asl_v2.pth --out /content/run_v3
"""
import argparse, copy, json, os, time

import torch
from super_gradients.training import Trainer, models
from super_gradients.training.dataloaders.dataloaders import (
    coco_detection_yolo_format_train, coco_detection_yolo_format_val)
from super_gradients.training.losses import PPYoloELoss
from super_gradients.training.metrics import DetectionMetrics, DetectionMetrics_050
from super_gradients.training.models.detection_models.pp_yolo_e import PPYoloEPostPredictionCallback
from super_gradients.training.utils.early_stopping import EarlyStop
from super_gradients.training.utils.callbacks import Phase

CLASSES = [chr(ord("A") + i) for i in range(26)]

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--ckpt", required=True, help="v2 checkpoint to continue from")
ap.add_argument("--out", default="run_v3")
ap.add_argument("--epochs", type=int, default=50)
ap.add_argument("--polish_epochs", type=int, default=6)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--patience", type=int, default=12)
ap.add_argument("--degrees", type=float, default=15.0, help="max random tilt in degrees")
ap.add_argument("--smoke", action="store_true", help="tiny CPU run to check the pipeline end to end")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
cuda = torch.cuda.is_available()


def post_cb():
    return PPYoloEPostPredictionCallback(score_threshold=0.01, nms_top_k=1000, max_predictions=300, nms_threshold=0.7)


def metrics():
    common = dict(score_thres=0.1, top_k_predictions=300, num_cls=26, normalize_targets=True, post_prediction_callback=post_cb())
    return [DetectionMetrics(**common), DetectionMetrics_050(**common)]


def loader(split, train, no_mosaic=False):
    ds = {"data_dir": args.data, "images_dir": f"{split}/images", "labels_dir": f"{split}/labels", "classes": CLASSES}
    dl = {"batch_size": args.batch, "num_workers": args.workers}
    if train:
        d = coco_detection_yolo_format_train(dataset_params=ds, dataloader_params=dl)
        tf = d.dataset.dataset_params["transforms"]
        # small tilt only: in ASL, orientation changes the letter (G/Q, K/P), so large rotations would teach wrong labels
        for t in tf:
            if isinstance(t, dict) and "DetectionRandomAffine" in t:
                t["DetectionRandomAffine"]["degrees"] = args.degrees
        if no_mosaic:
            kept = [t for t in tf if not (isinstance(t, dict) and ({"DetectionMosaic", "DetectionMixup"} & set(t)))]
            for t in kept:  # gentler geometry for the polish stage
                if isinstance(t, dict) and "DetectionRandomAffine" in t:
                    t["DetectionRandomAffine"].update(scales=0.25, translate=0.1)
            ds2 = dict(ds, transforms=kept)
            d = coco_detection_yolo_format_train(dataset_params=ds2, dataloader_params=dl)
        return d
    return coco_detection_yolo_format_val(dataset_params=ds, dataloader_params=dl)


def params(epochs, lr, warmup, mosaic_stage):
    p = {
        "silent_mode": False,
        "average_best_models": True,
        "warmup_mode": "linear_epoch_step", "warmup_initial_lr": lr / 100, "lr_warmup_epochs": warmup,
        "initial_lr": lr, "lr_mode": "cosine", "cosine_final_lr_ratio": 0.05,
        "optimizer": "AdamW", "optimizer_params": {"weight_decay": 5e-4},
        "zero_weight_decay_on_bias_and_bn": True,
        "ema": True, "ema_params": {"decay": 0.998, "decay_type": "threshold"},
        "max_epochs": epochs,
        "mixed_precision": cuda,
        "loss": PPYoloELoss(use_static_assigner=False, num_classes=26, reg_max=16),
        "valid_metrics_list": metrics(),
        "metric_to_watch": "mAP@0.50:0.95",
        "greater_metric_to_watch_is_better": True,
        "phase_callbacks": [EarlyStop(Phase.VALIDATION_EPOCH_END, monitor="mAP@0.50:0.95", mode="max",
                                      patience=args.patience, verbose=True)] if mosaic_stage else [],
    }
    if args.smoke:
        p.update(max_train_batches=2, max_valid_batches=2, average_best_models=False)
    return p


def val_score(ckpt_path, val):
    m = models.get("yolo_nas_s", num_classes=26, checkpoint_path=ckpt_path)
    r = Trainer(experiment_name="score", ckpt_root_dir=args.out).test(model=m, test_loader=val, test_metrics_list=metrics())
    return {k: float(v) for k, v in r.items() if "mAP" in k}


def best_ckpt(run_dir):
    for name in ("average_model.pth", "ckpt_best.pth"):
        p = os.path.join(run_dir, name)
        if os.path.exists(p):
            return p
    # super-gradients >= 3.x nests runs in RUN_<timestamp> folders
    runs = sorted(d for d in os.listdir(run_dir) if d.startswith("RUN_"))
    for name in ("average_model.pth", "ckpt_best.pth"):
        p = os.path.join(run_dir, runs[-1], name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(run_dir)


t0 = time.time()
val = loader("valid", train=False)
report = {"v2": val_score(args.ckpt, val)}
print("v2 (current model) on validation:", report["v2"])

# ---- Stage A: continue training with the full augmentation pipeline
model = models.get("yolo_nas_s", num_classes=26, checkpoint_path=args.ckpt)
ta = Trainer(experiment_name="stageA", ckpt_root_dir=args.out)
ta.train(model=model, training_params=params(args.epochs, args.lr, 3, True),
         train_loader=loader("train", True), valid_loader=val)
ck_a = best_ckpt(os.path.join(args.out, "stageA"))
report["stageA"] = val_score(ck_a, val)
print("stage A on validation:", report["stageA"])

# ---- Stage B: polish on un-mosaicked images
model = models.get("yolo_nas_s", num_classes=26, checkpoint_path=ck_a)
tb = Trainer(experiment_name="stageB", ckpt_root_dir=args.out)
tb.train(model=model, training_params=params(args.polish_epochs, args.lr / 10, 1, False),
         train_loader=loader("train", True, no_mosaic=True), valid_loader=val)
ck_b = best_ckpt(os.path.join(args.out, "stageB"))
report["stageB"] = val_score(ck_b, val)
print("stage B on validation:", report["stageB"])

# ---- Pick the winner on validation mAP@0.50:0.95 (v2 included, so we never ship a regression)
cands = {"v2": args.ckpt, "stageA": ck_a, "stageB": ck_b}
key = "mAP@0.50:0.95"
winner = max(cands, key=lambda k: report[k].get(key, -1))
report["winner"] = winner
report["minutes"] = round((time.time() - t0) / 60, 1)
print(f"\nWINNER on validation: {winner}  ({report[winner]})")

out_onnx = os.path.join(args.out, "yolo_nas_s_asl_v3.onnx")
best = models.get("yolo_nas_s", num_classes=26, checkpoint_path=cands[winner])
models.convert_to_onnx(model=best, input_shape=(3, 640, 640), out_path=out_onnx)
if winner != "v2":
    torch.save(torch.load(cands[winner], map_location="cpu"), os.path.join(args.out, "ckpt_best_v3.pth"))
json.dump(report, open(os.path.join(args.out, "train_v3_report.json"), "w"), indent=1)
print("saved", out_onnx)
