"""Pick a few photos of chosen letters from a public ASL dataset ZIP (ASL-HG, Mendeley Data, CC BY 4.0, 10 signers).

Citation: Pranto et al., "ASL-HG: American Sign Language Hand Gesture Image Dataset", Mendeley Data, V1, 2025,
doi:10.17632/j4y5w2c8w9.1  (https://data.mendeley.com/datasets/j4y5w2c8w9/1)

The ZIP has one folder per class (A-Z, 0-9). Only the wanted letters are extracted, evenly spaced through each folder's
sorted file list so that several signers are covered. The ZIP is read in place with HTTP range requests when --url is given
(falls back to a full download), or read from disk with --zip.

  python fetch_extra_photos.py --zip /content/drive/MyDrive/asl_v3/ASL_Raw_Images.zip --letters NMIKOQTU --per_letter 40 --out /content/extra_photos
  python fetch_extra_photos.py --url <direct zip url> ...
"""
import argparse, os, pathlib, re, subprocess, sys, zipfile

ap = argparse.ArgumentParser()
ap.add_argument("--zip", help="local ZIP path")
ap.add_argument("--url", help="direct ZIP download URL")
ap.add_argument("--letters", default="NMIKOQTU")
ap.add_argument("--per_letter", type=int, default=40)
ap.add_argument("--out", required=True)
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

out = pathlib.Path(args.out)
for L in sorted(letters):
    names = sorted(by_letter[L])
    if not names:
        print(f"{L}: NOTHING FOUND (folder naming differs?) - sample entry:", z.namelist()[:3])
        continue
    k = min(args.per_letter, len(names))
    pick = [names[int(i * len(names) / k)] for i in range(k)]
    (out / L).mkdir(parents=True, exist_ok=True)
    for n in pick:
        (out / L / ("hg_" + re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(n)))).write_bytes(z.read(n))
    print(f"{L}: {len(names)} in zip, took {k}")
