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
| Data | Roboflow *American Sign Language Letters* v6 (504 train / 144 val / 72 test images), plus extra photos of 8 letters from ASL-HG in the last round (v3, below) |
| Model version | **v3** (v2 and v1 are kept in `models/` and `results/`) |
| Test mAP@0.5 | **0.965** (72 held-out photos) |
| Test mAP@0.5:0.95 | **0.905** |
| Recall (max 100 dets) | 0.925 |
| Top-1 letter accuracy | **91.7 %** (highest-scoring box has the right letter) |
| ONNX export | 12.2 M params (fused) · 49 MB · input 1×3×640×640, raw BGR 0–255 |
| int8 for the browser | **15.1 MB** · test mAP@0.5 0.965 · mAP@0.5:0.95 0.810 · top-1 91.7 % · box-regression layers kept in full precision |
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

**Round 3 (v3): more signers for the weak letters.** v2's per-letter errors were concentrated on a few near-identical closed-fist handshapes, and a check on people it had never seen made this worse: on 160 photos of two held-out signers, v2 read **N as J every time (0/20)** and got M right only 3/20 times. v3 adds public photos of **N, M, I, K, O, Q, T and U** from the ASL-HG dataset (10 volunteers, varied backgrounds). Signers P1–P7 are used to train (42 photos per letter), P8 to validate, and **P9 and P10 are never touched**. Boxes for the new photos were drawn by v2 and checked by eye on contact sheets, and the letter label comes from the dataset. v3 continues from v2 (AdamW, lr 1e-4, ±15° rotation, early stopping on validation mAP@0.5:0.95, 81 minutes on a T4). See `notebooks/finetune_v3_colab.ipynb`, `yolo_nas_detector/train_v3.py`, `build_own_dataset.py`, `fetch_extra_photos.py` and `results/train_v3_report.json`.

| | v2 | **v3** |
|---|---|---|
| Held-out signers (160 photos, 8 letters), top-1 | 70.0 % (N 0/20, M 3/20, T 10/20) | **100 %** (every letter 20/20) |
| Original test, top-1, fp32 | 90.3 % | **91.7 %** |
| Original test, top-1, int8 (browser model) | 88.9 % | **91.7 %** |
| Original test mAP@0.5, int8 | 0.966 | 0.965 |
| Original test mAP@0.5:0.95, fp32 | 0.901 | 0.905 |
| Original test mAP@0.5:0.95, int8 | 0.850 | **0.810** |

What to read into this, and what not to:

- The 100 % is on new *people* but in the *same photo style* as the training photos (close-ups on plain walls). It shows v3 generalises across hands. It is **not** a webcam test.
- On the original 72-image test split the change is small: one more photo correct in fp32 (65 → 66 of 72) and two more in int8 (64 → 66). N goes from AP 0.73 to 1.0, but **M drops from 1.0 to 0.75 (int8 0.75, fp32 0.74) and V from 0.95 to 0.90**, and I is unchanged at 0.51. With 1–5 photos per letter one miss moves a letter's AP a lot, so treat these per-letter changes as noisy.
- The int8 model lost box tightness (mAP@0.5:0.95 0.850 → 0.810, recall 0.871 → 0.831) while mAP@0.5 is unchanged, so letters are found as often but the boxes are a little looser.
- v2's checkpoint, metrics and held-out-signer errors are kept for comparison (`results/exam_heldout_signers_v3.json`).

**Error analysis (v3).** I is still the weakest letter (AP 0.51 on the test split: one photo is read as D), followed by M (0.74) and V (0.90). The test split is small (1–5 photos per letter), so a single miss moves a letter's AP a lot. The mAP is scored with the same decoding as super-gradients' own validation (several labels per box, NMS per class), and `evaluate_onnx.py` reproduces it: super-gradients and this script agree on v1 to three decimal places.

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

`web_demo/` is a static page that runs the int8 v3 model (15.1 MB) with ONNX Runtime Web (WASM, multi-threaded). It shows boxes and the letter on a live webcam feed, types out letters you hold steady, and includes held-out test photos for visitors without a camera. The browser's pre- and post-processing matches the Python pipeline: on the sample photos it gives the same letters and the same boxes to within a few pixels. To run it locally, serve the folder with the COOP/COEP headers from `web_demo/_headers`. Any static host works (Netlify reads that file directly).

## Run it

```bash
# CNN classifier
pip install -r requirements-cnn.txt
python cnn_classifier/train_cnn.py              # optional retrain → smnist.h5
python cnn_classifier/realtime_cnn_webcam.py --model models/smnist.h5
python cnn_classifier/evaluate_cnn.py           # needs data/sign_mnist_test.csv

# YOLO-NAS detector (models/ has the v3 ONNX exports, the v2 ONNX exports and yolo_nas_s_asl_v2.pth, the PyTorch weights without training state)
pip install -r requirements-detector.txt
python yolo_nas_detector/onnx_webcam.py --model models/yolo_nas_s_asl_v3.onnx   # ONNX Runtime only
python yolo_nas_detector/webcam_detect.py --weights models/yolo_nas_s_asl_v2.pth  # PyTorch / super-gradients
python yolo_nas_detector/evaluate_onnx.py --model models/yolo_nas_s_asl_v3.onnx --data <ASL-Letters-v6 folder>
```

Training for the detector is in `notebooks/train_yolonas.ipynb`, a second-round fine-tune is in `notebooks/finetune_v2_colab.ipynb`, and the third round (extra signers for the weak letters, with a held-out-signer check) is in `notebooks/finetune_v3_colab.ipynb`. All need a GPU runtime and your own Roboflow API key. Model size and speed are the same in every round.

## Repository layout

```
cnn_classifier/      train_cnn.py · realtime_cnn_webcam.py · evaluate_cnn.py
yolo_nas_detector/   webcam_detect.py · onnx_webcam.py · export_onnx.py · evaluate_onnx.py · quantize_int8.py · train_v2.py · train_v3.py · build_own_dataset.py · fetch_extra_photos.py · compare_exam.py
web_demo/            in-browser webcam demo (index.html, int8 model, ONNX Runtime Web)
notebooks/           train_yolonas.ipynb · finetune_v2_colab.ipynb · finetune_v3_colab.ipynb
models/              smnist.h5 · yolo_nas_s_asl_v3.onnx (v3 fp32) · yolo_nas_s_asl_v3_int8.onnx (v3 int8, used by the browser demo) · yolo_nas_s_asl.onnx / yolo_nas_s_asl_int8.onnx (v2) · yolo_nas_s_asl_v2.pth (v2 weights, v3's starting point) · yolo_nas_s_asl_v1.pth (v2's starting point)
results/             metrics JSON, confusion matrix, classification report, per-class AP
```

## Limitations and next steps

- J and Z involve motion. A single-frame model can only learn a static snapshot of them, and the CNN dataset leaves them out.
- The detector's test split is small (72 images, 1–5 per letter), mostly from one signer and indoor scenes. More signers, lighting and backgrounds would make the score more trustworthy. The biggest single gain would now come from webcam-style photos of I, M and V (v3's extra data is close-ups on plain walls), and from a larger, multi-signer test split.
- Next: WebGPU inference for higher frame rates, a TFLite build for on-device mobile inference, and a landmark-sequence model for full words and the motion letters J and Z.

## Credits

- Sign Language MNIST dataset (Kaggle, tecperson). The CNN architecture is adapted from a public Kaggle reference notebook.
- *American Sign Language Letters* dataset by David Lee (Roboflow Universe).
- *ASL-HG: American Sign Language Hand Gesture Image Dataset*, Pranto et al., Mendeley Data, V1, 2025, doi:10.17632/j4y5w2c8w9.1, licensed CC BY 4.0. Used for the extra N, M, I, K, O, Q, T and U photos in v3.
- YOLO-NAS and super-gradients by Deci AI. The pre-trained YOLO-NAS weights carry Deci's own license terms.
