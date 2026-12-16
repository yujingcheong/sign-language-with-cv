"""Build the v3 training set: the original Roboflow data plus the user's own webcam/phone photos of the weak letters.

Own photos live in one folder per letter (the folder name is the letter), e.g.
    own_photos/N/IMG_0001.jpg ... IMG_0026.jpg
Photos are split by file name (= time order for phone and webcam photos):
    first  ... -> TRAIN  (labelled, added to the original train split)
    next 4     -> VALID  (labelled, added to the original valid split, used to pick the best checkpoint)
    last 6     -> EXAM   (NOT labelled, never trained on; only used to score v2 vs v3 on unseen real-world photos)
so take the last 6 photos of each letter in a different place / lighting / hand than the first 20.

Boxes: the v2 detector draws the hand box (its single most confident box, whatever letter it thinks it is);
the letter label always comes from the FOLDER, never from the model. Contact sheets are written so the boxes can be checked by eye.

Usage:
  python build_own_dataset.py --photos own_photos --orig American-Sign-Language-Letters-6 --out asl_v3 --model models/yolo_nas_s_asl.onnx
"""
import argparse, json, pathlib, shutil, sys

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from onnx_webcam import LETTERS, detect  # noqa: E402

try:  # iPhone photos (.heic)
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".bmp"}

ap = argparse.ArgumentParser()
ap.add_argument("--photos", default=None, help="optional: own photos, one folder per letter (split first->train, next 4->valid, last 6->exam)")
ap.add_argument("--orig", required=True)
ap.add_argument("--extra_valid", default=None, help="public photos of held-in signers used for VALID (labelled with v2 boxes)")
ap.add_argument("--extra_exam", default=None, help="flat folder of public photos of held-out signers: copied unlabelled into exam_own (names hg_<LETTER>_...)")
ap.add_argument("--extra", default=None, help="optional folder of public-dataset photos (extra_photos/<LETTER>/...): TRAIN only, never valid/exam")
ap.add_argument("--out", required=True)
ap.add_argument("--model", required=True, help="v2 fp32 ONNX, used only to draw the hand box")
ap.add_argument("--exam_n", type=int, default=6)
ap.add_argument("--val_n", type=int, default=4)
ap.add_argument("--max_side", type=int, default=640)
args = ap.parse_args()

photos = pathlib.Path(args.photos) if args.photos else None
orig, out = pathlib.Path(args.orig), pathlib.Path(args.out)
if out.exists():
    shutil.rmtree(out)
for s in ("train", "valid"):
    shutil.copytree(orig / s, out / s)          # original data first (images/ and labels/)
(out / "exam_own").mkdir(parents=True)
(out / "contact_sheets").mkdir()
sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])


def load(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")   # exif_transpose: phone photos are stored sideways
    r = args.max_side / max(im.size)
    if r < 1:
        im = im.resize((round(im.width * r), round(im.height * r)), Image.LANCZOS)
    return np.array(im)[:, :, ::-1].copy()                         # BGR for OpenCV


def hand_box(bgr):
    for conf in (0.25, 0.1, 0.03):
        d = detect(sess, bgr, conf=conf)
        if d:
            b, _, s = max(d, key=lambda x: x[2])
            h, w = bgr.shape[:2]
            x1, y1, x2, y2 = max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])
            if x2 - x1 >= 20 and y2 - y1 >= 20:
                return (x1, y1, x2, y2), float(s)
    return None, 0.0


summary, failures = {}, []


def add_labelled(f, L, split, stem, tiles, counts):
    """label one photo with the v2 hand box and write it into out/<split>; returns False if no hand was found"""
    bgr = load(f)
    box, score = hand_box(bgr)
    if box is None:
        failures.append(str(f))
        return False
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = box
    cv2.imwrite(str(out / split / "images" / f"{stem}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (out / split / "labels" / f"{stem}.txt").write_text(
        f"{LETTERS.index(L)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
    counts[split] += 1
    t = bgr.copy()
    k = max(h, w) / 640
    cv2.rectangle(t, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 0), max(2, int(4 * k)))
    tiles.append(cv2.putText(cv2.resize(t, (220, 220)), f"{L} {stem.split('_')[0][0]}{split[0]}", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2))
    return True

own = {}
if photos and photos.is_dir():
    for folder in sorted(p for p in photos.iterdir() if p.is_dir()):
        L = folder.name.strip().upper()
        if L in LETTERS:
            own[L] = sorted(f for f in folder.iterdir() if f.suffix.lower() in EXTS)
        else:
            print(f"skip folder '{folder.name}' (not a letter A-Z)")


def sub(root, L):
    d = pathlib.Path(root) / L if root else None
    return sorted(g for g in d.iterdir() if g.suffix.lower() in EXTS) if d and d.is_dir() else []


letters_here = sorted(set(own) | {L for L in LETTERS if sub(args.extra, L) or sub(args.extra_valid, L)})
for L in letters_here:
    files = own.get(L, [])
    n = len(files)
    exam = args.exam_n if n >= 14 else max(1, n // 4) if n else 0
    val = args.val_n if n >= 14 else max(1, n // 4) if n else 0
    n_train = max(0, n - exam - val)
    if 0 < n < 14:
        print(f"WARNING {L}: only {n} own photos - splitting {n_train}/{val}/{exam}")
    split_of = ["train"] * n_train + ["valid"] * val + ["exam"] * exam
    tiles = []
    counts = {"train": 0, "valid": 0, "exam": 0}
    for f, split in zip(files, split_of):
        stem = f"own_{L}_{f.stem}".replace(" ", "_")
        if split == "exam":
            cv2.imwrite(str(out / "exam_own" / f"{stem}.jpg"), load(f), [cv2.IMWRITE_JPEG_QUALITY, 92])
            counts["exam"] += 1
            continue
        add_labelled(f, L, split, stem, tiles, counts)
    # public-dataset photos for this letter: train signers -> train, held-in valid signer -> valid
    for root, split, key in ((args.extra, "train", "extra_train"), (args.extra_valid, "valid", "extra_valid")):
        counts[key] = 0
        for f in sub(root, L):
            c2 = {"train": 0, "valid": 0}
            if add_labelled(f, L, split, f"extra_{L}_{f.stem}".replace(" ", "_"), tiles, c2):
                counts[key] += 1
    summary[L] = counts
    if tiles:
        while len(tiles) % 6:
            tiles.append(np.full((220, 220, 3), 255, np.uint8))
        grid = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
        cv2.imwrite(str(out / "contact_sheets" / f"{L}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])

n_exam_pub = 0
if args.extra_exam and pathlib.Path(args.extra_exam).is_dir():
    for f in sorted(pathlib.Path(args.extra_exam).iterdir()):
        if f.suffix.lower() in EXTS:
            shutil.copy(f, out / "exam_own" / f.name)
            n_exam_pub += 1

report = {"exam_images": len(list((out / "exam_own").iterdir())), "per_letter": summary, "no_hand_found": failures,
          "train_images": len(list((out / "train" / "images").iterdir())),
          "valid_images": len(list((out / "valid" / "images").iterdir()))}
(out / "build_report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
