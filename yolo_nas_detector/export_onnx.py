"""Export the fine-tuned YOLO-NAS-S checkpoint to ONNX (640x640 input) for lightweight deployment.

Usage: python yolo_nas_detector/export_onnx.py --weights models/yolo_nas_s_asl_v2.pth --out models/yolo_nas_s_asl.onnx
"""
import argparse
from super_gradients.training import models

parser = argparse.ArgumentParser()
parser.add_argument("--weights", default="models/yolo_nas_s_asl_v2.pth")
parser.add_argument("--out", default="models/yolo_nas_s_asl.onnx")
args = parser.parse_args()

model = models.get("yolo_nas_s", num_classes=26, checkpoint_path=args.weights)
models.convert_to_onnx(model=model, input_shape=(3, 640, 640), out_path=args.out)
print("Saved", args.out)
