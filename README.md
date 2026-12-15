# Real-Time ASL Fingerspelling Recognition — CNN vs. YOLO-NAS

**▶ Live demo: [asl-letter-detection.netlify.app](https://asl-letter-detection.netlify.app)** (runs in your browser, nothing to install, and the video stays on your device)

Two computer-vision pipelines that read American Sign Language (ASL) letters from a live webcam:

1. **Classifier**: MediaPipe finds the hand, and a lightweight CNN trained on Sign Language MNIST classifies the cropped hand (24 static letters).
2. **Detector**: a YOLO-NAS-S model fine-tuned on real hand photos finds and labels the hand in one pass (26 letters, A–Z). It is exported to ONNX for lightweight deployment.

<p align="center"><img src="results/yolonas_predictions.jpg" width="720" alt="YOLO-NAS detections on held-out test photos"></p>
<!-- Replace with docs/demo.gif once the webcam recording is added -->

## Results

### 1. CNN classifier (Sign Language MNIST)

| Metric | Value |
|---|---|
| Test accuracy | **100.00 %** (7,172 / 7,172 images, 24 classes) |
| Macro F1 | 1.000 |
| Parameters / size | 264 K params · 3.2 MB (`models/smnist.h5`) |
| Latency (CPU, 1 image) | ~7.5 ms |

<img src="results/cnn_confusion_matrix.png" width="560" alt="CNN confusion matrix">

**Stress test.** A perfect benchmark score doesn't guarantee good results from a real camera, so I perturbed the test set:

| Test-set condition | Accuracy |
|---|---|
| Clean | 100.0 % |
| Shifted 3 px | 97.2 % |
| Rotated 15° | 98.2 % |
| Gaussian noise (σ = 0.1) | **31.3 %** |
| Pure random noise images | predicted with ~100 % confidence |

The model holds up to the geometric changes it saw in augmentation, but it collapses under sensor-style noise and is overconfident on inputs that aren't hands. Sign MNIST is 28×28 grayscale and was generated from a small set of source photos, so it is much cleaner than webcam frames. This is why I moved to a **detector trained on real photographs** (below).

### 2. YOLO-NAS-S detector (ASL Letters, real photos)

| Item | Value |
|---|---|
| Model | YOLO-NAS-S, 26 classes, 640×640 input |
| Data | Roboflow *American Sign Language Letters* v6 (504 train / 144 val / 72 test images) |
| Test mAP@0.5 | **0.966** (72 held-out photos) |
| Test mAP@0.5:0.95 | **0.901** |
| Recall (max 100 dets) | 0.919 |
| Top-1 letter accuracy | **90.3 %** (highest-scoring box has the right letter) |
| ONNX export | 12.2 M params (fused) · 49 MB · input 1×3×640×640, raw BGR 0–255 |
| int8 for the browser | **15.1 MB** · test mAP@0.5 0.966 · mAP@0.5:0.95 0.850 · box-regression layers kept in full precision |
| Latency (ONNX Runtime, 2-core CPU) | fp32 ~0.38 s / frame · int8 ~0.18 s / frame |

<img src="results/yolonas_per_class_ap50.png" width="720" alt="Per-letter AP@0.5">

<img src="results/yolonas_predictions.jpg" width="720" alt="Sample test-set detections">

**Training in two rounds (same model, same size and speed).**

| Test split (72 photos) | v1 | **v2** | Change |
|---|---|---|---|
| mAP@0.5 | 0.857 | **0.966** | +0.109 |
| mAP@0.5:0.95 | 0.779 | **0.901** | +0.122 |
| Top-1 letter accuracy | 73.6 % | **90.3 %** | +16.7 pts |
| Letters with perfect AP | 11 / 24 | **21 / 24** | +10 |

- **v1:** fine-tuned from COCO weights for 25 epochs (Adam, lr 5e-4, cosine, EMA, default YOLO-NAS augmentation: mosaic, mixup, affine, HSV, flip).
- **v2:** continued from v1 at a lower learning rate (AdamW, lr 2e-4) on a longer cosine schedule, with properly tuned EMA (v1's averaged over only about the last 10 steps) and early stopping on validation mAP@0.5:0.95 (it stopped around epoch 90). A 10-epoch polish on un-mosaicked images followed, but it scored no higher, so the stage-A model was kept. The checkpoint was chosen on the **validation** split only, and the test split was scored once at the end. See `notebooks/finetune_v2_colab.ipynb`, `yolo_nas_detector/train_v2.py` and `results/train_v2_report.json`. v1's metrics are kept in `results/yolonas_v1_metrics.json`.

**Error analysis (v2).** 21 of the 24 letters in the test split score a perfect AP. The remaining errors are between near-identical handshapes: **I (0.51)**, **N (0.73, confused with the closed-fist A, M and S)** and **V (0.95)**. The test split is small (1–5 photos per letter), so a single miss moves a letter's AP a lot. The mAP is scored with the same decoding as super-gradients' own validation (several labels per box, NMS per class), and `evaluate_onnx.py` reproduces it: super-gradients and this script agree on v1 to three decimal places.

## How it works

```mermaid
flowchart LR
    W[Webcam frame] --> A{Pipeline}
    A -->|Classifier| M[MediaPipe Hands<br/>21 landmarks] --> C[Crop + 28×28 grayscale] --> N[CNN<br/>3 conv blocks] --> S[5-frame majority vote<br/>+ cooldown] --> O[Letter + confidence]
    A -->|Detector| Y[YOLO-NAS-S<br/>640×640] --> P[Score threshold + NMS] --> O
```

- **Classifier path**: MediaPipe gives hand landmarks, and the bounding box (with a margin) is cropped, converted to grayscale and resized to 28×28 to match the training data. A 5-frame majority vote and a prediction cooldown steady the output.
- **Detector path**: one forward pass returns a box and a class for each hand. No separate hand detector is needed, and it covers the motion letters J and Z as static poses.

## Browser demo

`web_demo/` is a static page that runs the int8 v2 model (15.1 MB) with ONNX Runtime Web (WASM, multi-threaded). It shows boxes and the letter on a live webcam feed, types out letters you hold steady, and includes held-out test photos for visitors without a camera. The browser's pre- and post-processing matches the Python pipeline: on the sample photos it gives the same letters and the same boxes to within a few pixels. To run it locally, serve the folder with the COOP/COEP headers from `web_demo/_headers`. Any static host works (Netlify reads that file directly).

## Run it

```bash
# CNN classifier
pip install -r requirements-cnn.txt
python cnn_classifier/train_cnn.py              # optional retrain → smnist.h5
python cnn_classifier/realtime_cnn_webcam.py --model models/smnist.h5
python cnn_classifier/evaluate_cnn.py           # needs data/sign_mnist_test.csv

# YOLO-NAS detector (models/ has the v2 ONNX exports and yolo_nas_s_asl_v2.pth, the PyTorch weights without training state)
pip install -r requirements-detector.txt
python yolo_nas_detector/onnx_webcam.py --model models/yolo_nas_s_asl.onnx      # ONNX Runtime only
python yolo_nas_detector/webcam_detect.py --weights models/yolo_nas_s_asl_v2.pth  # PyTorch / super-gradients
python yolo_nas_detector/evaluate_onnx.py --model models/yolo_nas_s_asl.onnx --data <ASL-Letters-v6 folder>
```

Training for the detector is in `notebooks/train_yolonas.ipynb`, and a second-round fine-tune (same model size and speed) is in `notebooks/finetune_v2_colab.ipynb`. Both need a GPU runtime and your own Roboflow API key.

## Repository layout

```
cnn_classifier/      train_cnn.py · realtime_cnn_webcam.py · evaluate_cnn.py
yolo_nas_detector/   webcam_detect.py · onnx_webcam.py · export_onnx.py · evaluate_onnx.py · quantize_int8.py
web_demo/            in-browser webcam demo (index.html, int8 model, ONNX Runtime Web)
notebooks/           train_yolonas.ipynb
models/              smnist.h5 · yolo_nas_s_asl_v2.pth (weights) · yolo_nas_s_asl_v1.pth (v2's starting point) · yolo_nas_s_asl.onnx (v2 fp32) · yolo_nas_s_asl_int8.onnx (v2 int8)
results/             metrics JSON, confusion matrix, classification report, per-class AP
```

## Limitations and next steps

- J and Z involve motion. A single-frame model can only learn a static snapshot of them, and the CNN dataset leaves them out.
- The detector's test split is small (72 images, 1–5 per letter), mostly from one signer and indoor scenes. More signers, lighting and backgrounds would make the score more trustworthy. The biggest single gain would now come from extra I, N, M and A examples, since near-identical handshapes cause the remaining errors.
- Next: WebGPU inference for higher frame rates, a TFLite build for on-device mobile inference, and a landmark-sequence model for full words and the motion letters J and Z.

## Credits

- Sign Language MNIST dataset (Kaggle, tecperson). The CNN architecture is adapted from a public Kaggle reference notebook.
- *American Sign Language Letters* dataset by David Lee (Roboflow Universe).
- YOLO-NAS and super-gradients by Deci AI. The pre-trained YOLO-NAS weights carry Deci's own license terms.
