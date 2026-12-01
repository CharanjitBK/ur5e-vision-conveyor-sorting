"""Downloads the trained YOLO11n-OBB weights (best.pt) from Google Drive.
Usage:  python3 common/download_weights.py [DEST=data/yolo_runs/obb_n/weights/best.pt]
Standard library only (no gdown needed).  Set DRIVE_FILE_ID below once the file is shared
("Anyone with the link").  Optionally set SHA256 to verify the download.
Note: Ultralytics weights are covered by AGPL-3.0 (see README)."""
import sys, os, hashlib, urllib.request

DRIVE_FILE_ID = '1qWcKJTLxPrSG5xkQxeBESMMyv-OzEjky'   # the part between /d/ and /view in the share link
SHA256 = ''                                   # optional: output of  sha256sum best.pt

dest = sys.argv[1] if len(sys.argv) > 1 else 'data/yolo_runs/obb_n/weights/best.pt'
if DRIVE_FILE_ID.startswith('PASTE'):
    sys.exit('Set DRIVE_FILE_ID in this script first (see the README, section "Weights").')

os.makedirs(os.path.dirname(dest) or '.', exist_ok=True)
url = f'https://drive.google.com/uc?export=download&id={DRIVE_FILE_ID}'
print('downloading', url)
urllib.request.urlretrieve(url, dest)

with open(dest, 'rb') as f:
    head = f.read(64)
    if head.lstrip().lower().startswith((b'<!doctype', b'<html')):
        os.remove(dest)
        sys.exit('Drive returned a web page, not the file. Check that sharing is "Anyone with the link".')
    h = hashlib.sha256(head + f.read()).hexdigest()
print('saved', dest, f'({os.path.getsize(dest) / 1e6:.1f} MB), sha256 {h}')
if SHA256 and h != SHA256:
    sys.exit('checksum mismatch: the file differs from the published weights')
