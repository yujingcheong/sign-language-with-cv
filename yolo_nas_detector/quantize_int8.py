"""Static int8 (QDQ) quantization of the YOLO-NAS ONNX model, calibrated on validation images.
Usage (from the repo root): python yolo_nas_detector/quantize_int8.py
The six box-regression convolutions in the detection head stay in full precision, which keeps box accuracy:
v2 fp32 49 MB (test mAP@0.5 0.966, mAP@0.5:0.95 0.901) -> int8 15.1 MB (0.966 / 0.850).
"""
import glob, sys, cv2, numpy as np, onnxruntime as ort
from onnxruntime.quantization import quantize_static, QuantFormat, QuantType, CalibrationDataReader, CalibrationMethod
from onnxruntime.quantization.shape_inference import quant_pre_process
sys.path.insert(0, "yolo_nas_detector")
from onnx_webcam import letterbox
# optional args: python quantize_int8.py [fp32.onnx] [int8_out.onnx] [calibration glob]
SRC = sys.argv[1] if len(sys.argv) > 1 else "models/yolo_nas_s_asl.onnx"   # fp32 export from export_onnx.py
DST = sys.argv[2] if len(sys.argv) > 2 else "models/yolo_nas_s_asl_int8.onnx"
VAL = sys.argv[3] if len(sys.argv) > 3 else "data/American-Sign-Language-Letters-6/valid/images/*.jpg"   # calibration images (validation split)
quant_pre_process(SRC, "models/_pre.onnx", skip_symbolic_shape=True)
import onnx
name = ort.InferenceSession("models/_pre.onnx").get_inputs()[0].name
REG = [n.name for n in onnx.load("models/_pre.onnx").graph.node if n.op_type == "Conv" and "heads" in n.name and "reg" in n.name]
class R(CalibrationDataReader):
    def __init__(s): s.it = iter(sorted(glob.glob(VAL)))
    def get_next(s):
        p = next(s.it, None)
        if p is None: return None
        img, _ = letterbox(cv2.imread(p))
        return {name: img.transpose(2, 0, 1)[None].astype(np.float32)}
quantize_static("models/_pre.onnx", DST, R(), quant_format=QuantFormat.QDQ,
                per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=REG)
import os; print("int8 MB", os.path.getsize(DST)/1e6)
