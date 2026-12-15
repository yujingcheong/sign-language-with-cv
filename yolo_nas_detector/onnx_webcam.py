"""Run the exported YOLO-NAS ONNX model with ONNX Runtime only (no PyTorch / super-gradients needed).

Usage:
    python yolo_nas_detector/onnx_webcam.py --model models/yolo_nas_s_asl.onnx          # webcam
    python yolo_nas_detector/onnx_webcam.py --model models/yolo_nas_s_asl.onnx --image hand.jpg
"""
import argparse
import time
import cv2
import numpy as np
import onnxruntime as ort

LETTERS = [chr(ord("A") + i) for i in range(26)]
SIZE = 640


def letterbox(img, size=SIZE):
    """Resize keeping aspect ratio and pad to a square, as in training (DetectionPaddedRescale)."""
    h, w = img.shape[:2]
    r = size / max(h, w)
    resized = cv2.resize(img, (int(w * r), int(h * r)))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    return canvas, r


def detect(session, frame, conf=0.4, iou=0.5):
    img, r = letterbox(frame)
    # The exported graph does its own colour conversion and /255 scaling, so it takes raw 0-255 BGR pixels.
    x = img.transpose(2, 0, 1)[None].astype(np.float32)
    boxes, scores = session.run(None, {session.get_inputs()[0].name: x})
    boxes, scores = boxes[0], scores[0]           # (8400, 4) xyxy, (8400, 26) class scores
    cls = scores.argmax(1)
    best = scores.max(1)
    keep = best > conf
    boxes, best, cls = boxes[keep] / r, best[keep], cls[keep]
    xywh = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes]
    idx = cv2.dnn.NMSBoxes(xywh, best.tolist(), conf, iou)
    return [(boxes[i], LETTERS[cls[i]], float(best[i])) for i in np.array(idx).flatten()]


def draw(frame, dets):
    k = max(frame.shape[:2]) / 640          # scale line width and text to the image size
    t = max(2, int(3 * k))
    for (x1, y1, x2, y2), letter, score in dets:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(frame, p1, p2, (0, 200, 0), t)
        label = f"{letter} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0 * k, t)
        y = max(th + 4, p1[1])
        cv2.rectangle(frame, (p1[0], y - th - int(8 * k)), (p1[0] + tw + int(6 * k), y), (0, 200, 0), -1)
        cv2.putText(frame, label, (p1[0] + int(3 * k), y - int(4 * k)), cv2.FONT_HERSHEY_SIMPLEX, 1.0 * k, (255, 255, 255), t)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/yolo_nas_s_asl.onnx")
    ap.add_argument("--image")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--conf", type=float, default=0.4)
    args = ap.parse_args()

    session = ort.InferenceSession(args.model, providers=ort.get_available_providers())

    if args.image:
        frame = cv2.imread(args.image)
        dets = detect(session, frame, args.conf)
        print([(letter, round(score, 3)) for _, letter, score in dets])
        cv2.imwrite("prediction.jpg", draw(frame, dets))
        return

    cap = cv2.VideoCapture(args.camera)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.time()
        dets = detect(session, frame, args.conf)
        fps = 1 / max(time.time() - t, 1e-6)
        frame = draw(frame, dets)
        cv2.putText(frame, f"{fps:.1f} FPS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        cv2.imshow("ASL letter detection (ONNX)", frame)
        if cv2.waitKey(1) & 0xFF == 27:   # Esc to quit
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
