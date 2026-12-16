"""Pick a few photos of chosen letters from a public ASL dataset ZIP (ASL-HG, Mendeley Data, CC BY 4.0, 10 signers).

Citation: Pranto et al., "ASL-HG: American Sign Language Hand Gesture Image Dataset", Mendeley Data, V1, 2025,
doi:10.17632/j4y5w2c8w9.1  (https://data.mendeley.com/datasets/j4y5w2c8w9/1)

The ZIP has one folder per class (A-Z, 0-9). Only the wanted letters are extracted, evenly spaced through each folder's
sorted file list so that several signers are covered. The ZIP is read in place with HTTP range requests when --url is given
(falls back to a full download), or read from disk with --zip.

  python fetch_extra_photos.py --zip /content/drive/MyDrive/asl_v3/ASL_Raw_Images.zip --letters NMIKOQTU --out /content/extra_photos
  python fetch_extra_photos.py --url <direct zip url> ...
"""
import argparse, os, pathlib, re, subprocess, sys, zipfile

ap = argparse.ArgumentParser()
ap.add_argument("--zip", help="local ZIP path")
ap.add_argument("--url", help="direct ZIP download URL")
ap.add_argument("--letters", default="NMIKOQTU")
ap.add_argument("--train_signers", default="1-7", help="signers whose photos are used for TRAINING, e.g. 1-7")
ap.add_argument("--valid_signers", default="8")
ap.add_argument("--exam_signers", default="9,10", help="signers never trained on: the held-out EXAM")
ap.add_argument("--train_per_signer", type=int, default=6)
ap.add_argument("--valid_per_signer", type=int, default=4)
ap.add_argument("--exam_per_signer", type=int, default=10)
ap.add_argument("--out", required=True, help="train photos go to <out>/<LETTER>/; valid to <out>_valid/<LETTER>/; exam to <out>_exam/ (flat)")
args = ap.parse_args()

IMG = (".jpg", ".jpeg", ".png", ".webp")
letters = set(args.letters.upper())


def open_zip():
    if args.zip:
        return zipfile.ZipFile(args.zip)
    if not args.url:
        sys.exit("give --zip or --url")
    try:
        from remotezip import RemoteZip
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "remotezip"])
        from remotezip import RemoteZip
    try:
        return RemoteZip(args.url)
    except Exception as e:                       # server without range support: download it whole
        print("range read failed (", e, ") - downloading the whole ZIP")
        tmp = "/content/_asl_hg.zip"
        subprocess.check_call(["wget", "-q", "-O", tmp, args.url])
        return zipfile.ZipFile(tmp)


def class_of(name):
    """letter of the class folder an entry sits in: '.../N/img.jpg', '.../Letter_N/img.jpg', ..."""
    parts = [p for p in name.split("/") if p][:-1]
    for p in reversed(parts):
        m = re.fullmatch(r"(?:[A-Za-z]+[ _-])?([A-Za-z])", p.strip())
        if m:
            return m.group(1).upper()
    return None


z = open_zip()
if not any(n.lower().endswith(IMG) for n in z.namelist()):        # "Download All" = outer ZIP holding ASL_Raw_Images.zip
    inner = [n for n in z.namelist() if n.lower().endswith(".zip") and "raw" in n.lower()]
    if not inner:
        sys.exit("no images and no raw-images ZIP inside: " + str(z.namelist()[:10]))
    print("opening inner ZIP", inner[0])
    z.extract(inner[0], "/content/_asl_hg_inner")
    z = zipfile.ZipFile(os.path.join("/content/_asl_hg_inner", inner[0]))
by_letter = {L: [] for L in letters}
for n in z.namelist():
    if n.lower().endswith(IMG):
        L = class_of(n)
        if L in letters:
            by_letter[L].append(n)

def signers(spec):
    r = set()
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-"); r |= set(range(int(lo), int(hi) + 1))
        elif part.strip():
            r.add(int(part))
    return r


def signer_of(name):
    m = re.search(r"(?:^|/)P(\d+)_", name)
    return int(m.group(1)) if m else None


groups = [("train", signers(args.train_signers), args.train_per_signer, pathlib.Path(args.out)),
          ("valid", signers(args.valid_signers), args.valid_per_signer, pathlib.Path(args.out + "_valid")),
          ("exam", signers(args.exam_signers), args.exam_per_signer, pathlib.Path(args.out + "_exam"))]
assert not (groups[0][1] & groups[1][1] or groups[0][1] & groups[2][1] or groups[1][1] & groups[2][1]), "signer sets overlap"
for L in sorted(letters):
    names = by_letter[L]
    if not names:
        print(f"{L}: NOTHING FOUND (folder naming differs?) - sample entry:", z.namelist()[:3])
        continue
    line = []
    for gname, sset, per, dest in groups:
        n_got = 0
        for sg in sorted(sset):
            mine = sorted(n for n in names if signer_of(n) == sg)
            k = min(per, len(mine))
            for n in [mine[int(i * len(mine) / k)] for i in range(k)]:
                if gname == "exam":
                    target = dest / f"hg_{L}_P{sg}_{pathlib.Path(n).stem.split('_')[-1]}.jpg"     # hg_<LETTER>_...: true letter = 2nd field
                else:
                    target = dest / L / f"hg_P{sg}_{os.path.basename(n)}"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(n))
                n_got += 1
        line.append(f"{gname} {n_got}")
    print(f"{L}: {len(names)} in zip ->", ", ".join(line))
