"""Generate FOV (field-of-view) masks for GDRBench images.

GDRNet's FundusAug multiplies the augmented image by a mask that marks the
circular retina region, so the synthetic halo/hole/spot artifacts stay inside
the fundus and do not bleed onto the black border.

The official masks are behind a SharePoint link that needs a login, so we
derive them from the images themselves: the retina is the bright connected
region against a near-black background, which a simple threshold plus a
largest-contour fill recovers reliably at the preprocessed resolution.

Output mirrors the images tree, with "images" swapped for "masks", which is the
layout dataset/GDRBench.py expects.

Usage:
    python data_prep/fov_masks.py --root <repo>/datasets/GDRBench
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np


def build_mask(img_bgr, thresh=10):
    """Return a uint8 {0,255} mask of the circular fundus region."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # the border is near-black; a low absolute threshold separates it from the
    # retina without discarding dark lesions inside the FOV
    _, binary = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)

    # close small gaps so dark lesions near the rim do not split the region
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros(gray.shape, dtype=np.uint8)
    if not contours:
        # fully black or unreadable: fall back to keeping everything, which
        # makes FundusAug a no-op rather than blanking the image
        mask[:] = 255
        return mask

    largest = max(contours, key=cv2.contourArea)
    # if the bright region is implausibly small the threshold failed; keep all
    if cv2.contourArea(largest) < 0.05 * gray.size:
        mask[:] = 255
        return mask

    cv2.drawContours(mask, [largest], -1, color=255, thickness=cv2.FILLED)
    return mask


def process_one(args):
    img_path, mask_path = args
    try:
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            return img_path, 'unreadable'
        mask = build_mask(img)
        os.makedirs(os.path.dirname(mask_path), exist_ok=True)
        # PNG keeps the mask binary; JPEG would introduce gray fringe values
        ok = cv2.imwrite(mask_path, mask)
        return img_path, 'ok' if ok else 'write_failed'
    except Exception as exc:  # keep one bad file from killing the sweep
        return img_path, 'error: {}'.format(exc)


def collect_pairs(root, domains):
    """Read the split files so we only build masks for images actually used."""
    split_dir = os.path.join(root, 'splits')
    image_dir = os.path.join(root, 'images')
    mask_dir = os.path.join(root, 'masks')

    rel_paths = set()
    for dname in domains:
        for suffix in ('_train.txt', '_crossval.txt'):
            split_file = os.path.join(split_dir, dname + suffix)
            if not os.path.isfile(split_file):
                print('  missing split file: {}'.format(split_file))
                continue
            with open(split_file) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rel_paths.add(line.split(' ')[0])

    pairs = []
    for rel in sorted(rel_paths):
        img_path = os.path.join(image_dir, rel)
        mask_path = os.path.join(mask_dir, rel)
        pairs.append((img_path, mask_path))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='GDRBench root (contains images/ and splits/)')
    ap.add_argument('--domains', nargs='+',
                    default=['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR'])
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    pairs = collect_pairs(args.root, args.domains)
    print('{} images listed in splits'.format(len(pairs)))

    missing_img = [p for p in pairs if not os.path.isfile(p[0])]
    if missing_img:
        print('WARNING: {} listed images are missing on disk, e.g. {}'.format(
            len(missing_img), missing_img[0][0]))
    pairs = [p for p in pairs if os.path.isfile(p[0])]

    if not args.overwrite:
        before = len(pairs)
        pairs = [p for p in pairs if not os.path.isfile(p[1])]
        print('{} masks already exist, {} to build'.format(before - len(pairs), len(pairs)))

    if not pairs:
        print('nothing to do')
        return

    failures = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(process_one, p) for p in pairs]
        for fut in as_completed(futures):
            path, status = fut.result()
            done += 1
            if status != 'ok':
                failures.append((path, status))
            if done % 1000 == 0:
                print('  {}/{}'.format(done, len(pairs)), flush=True)

    print('built {} masks, {} failures'.format(done - len(failures), len(failures)))
    for path, status in failures[:20]:
        print('  FAIL {} -> {}'.format(path, status))
    if failures:
        sys.exit(1)


if __name__ == '__main__':
    main()
