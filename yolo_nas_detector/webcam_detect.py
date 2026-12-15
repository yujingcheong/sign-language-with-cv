"""Real-time ASL letter detection from the webcam with the fine-tuned YOLO-NAS-S checkpoint.

Usage (from the repo root):
    python yolo_nas_detector/webcam_detect.py --weights models/yolo_nas_s_asl_v2.pth

models/yolo_nas_s_asl_v2.pth holds the trained v2 weights (training state stripped, 77 MB).
"""
import argparse
import torch
from super_gradients.training import models

parser = argparse.ArgumentParser()
parser.add_argument("--weights", default="models/yolo_nas_s_asl_v2.pth")
args = parser.parse_args()

model = models.get("yolo_nas_s", num_classes=26, checkpoint_path=args.weights)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

# fp16 + layer fusion for faster inference on GPU
model.predict_webcam(fp16=(device == "cuda"), fuse_model=True)
