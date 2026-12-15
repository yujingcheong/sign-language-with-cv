"""Real-time ASL letter detection from the webcam with the fine-tuned YOLO-NAS-S checkpoint.

Usage (from the repo root):
    python yolo_nas_detector/webcam_detect.py --weights models/ckpt_best.pth

The PyTorch checkpoint (~256 MB) is too large for git; the exported ONNX models in models/ need only onnx_webcam.py.
"""
import argparse
import torch
from super_gradients.training import models

parser = argparse.ArgumentParser()
parser.add_argument("--weights", default="models/ckpt_best.pth")
args = parser.parse_args()

model = models.get("yolo_nas_s", num_classes=26, checkpoint_path=args.weights)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

# fp16 + layer fusion for faster inference on GPU
model.predict_webcam(fp16=(device == "cuda"), fuse_model=True)
