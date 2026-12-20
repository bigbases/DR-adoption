"""nmc task 4a: NMC originals -> GDRBench-format 512x512 images (CPU). Writes OUT/prep512/NMC_I#####.png and
OUT/task4/prep_qc.csv, examples.

Procedure (GDRBench's own released code, as lesion_releases reproduced it):
  0. (NMC-specific) black out two camera marks burned into the originals, the same boxes in every image:
     - date/time stamp: x 350-716, y 0-44 px of the 2144x1424 original (stamp in 2,364 images at x 359-705, y 0-36);
     - yellow corner triangle: x 0-16, y 0-16 (10x10 px triangle at the (0,0) corner in 2,336 images). rvsize's
       background flood fill starts at (0,0); with the triangle there it fails and the fundus circle is mis-found
       (centre x ~768, radius ~1122 instead of ~1077 / ~826; 2,336 of 2,337 such failures in a first pass).
  1. DGDR/GDRBench/codes/rvsize.ipynb code cells executed as-is (the __main__ demo cell skipped):
     imread (cv2, BGR->RGB) -> process_without_gb: fundus-circle mask (threshold + flood fill), zero outside the
     circle, crop to the circle box, zero-pad to a square.
  2. torchvision Resize([512, 512]) on the PIL image (= rb_and_resize), saved as lossless PNG.
The truncated JPEG is decoded as far as OpenCV can and flagged (file_corrupt).

  python data_prep/nmc_images.py --procs 40
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image

import nmc_common as C  # noqa: E402

PROJ = PROJ_ROOT
RVSIZE = os.path.join(REPO, 'DGDR', 'GDRBench', 'codes', 'rvsize.ipynb')
STAMP = (350, 0, 716, 44)   # x0, y0, x1, y1 (exclusive)
CORNER = (0, 0, 16, 16)
_RV = None


def rv():
    global _RV
    if _RV is None:
        nb = json.load(open(RVSIZE))
        src = '\n'.join(''.join(c['source']) for c in nb['cells']
                        if c['cell_type'] == 'code' and '__main__' not in ''.join(c['source']))
        ns = {}
        exec(compile(src, RVSIZE, 'exec'), ns)
        from torchvision.transforms import transforms
        ns['_resize'] = transforms.Resize([512, 512])
        _RV = ns
    return _RV


def cyan(a):
    a = a.astype(int)
    return int(((a[..., 1] > 150) & (a[..., 2] > 120) & (a[..., 0] < 120)).sum())


def one(args):
    raw, serial = args
    ns = rv()
    img = ns['imread'](os.path.join(C.RAW_IMG, raw))          # RGB
    h, w = img.shape[:2]
    x0, y0, x1, y1 = STAMP
    stamp_px = cyan(img[y0:y1, x0:x1])
    img[y0:y1, x0:x1] = 0
    corner_px = int((img[:CORNER[3], :CORNER[2]].max(2) > 60).sum())
    img[:CORNER[3], :CORNER[2]] = 0
    mask, bbox, center, radius = ns['get_mask'](img)
    rimg, _, rmask = ns['process_without_gb'](img.copy())
    r = ns['_resize'](Image.fromarray(rimg.astype(np.uint8)))
    out = C.prep_path(serial)
    r.save(out)
    a = np.asarray(r)
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    return dict(image_id=serial, orig_w=w, orig_h=h, stamp_cyan_px=stamp_px, center_y=round(float(center[0]), 1),
                center_x=round(float(center[1]), 1), corner_marker_px=corner_px, radius=int(radius), crop_h=int(rimg.shape[0]),
                circle_frac_of_height=round(2 * radius / h, 4), mask_frac=round(float((rmask > 0).mean()), 4),
                mean_gray_in_mask=round(float(g[cv2.resize(rmask, (512, 512)) > 0].mean()), 2),
                cyan_px_after=cyan(a), file_corrupt=raw in C.CORRUPT)


def examples(img_s, n=4):
    """Before / after pairs of a few main-set images, stamp box blacked out in 'before' too."""
    import csv
    rows = [r for r in csv.DictReader(open(os.path.join(C.OUT, 'task1', 'images.csv'))) if r['in_main'] == 'True']
    inv = {v: k for k, v in img_s.items()}
    rng = np.random.default_rng([C.SPLIT_SEED, 4])
    pick = [rows[i] for i in rng.choice(len(rows), n, replace=False)]
    od = os.path.join(C.OUT, 'task4', 'examples')
    os.makedirs(od, exist_ok=True)
    for r in pick:
        im = np.asarray(Image.open(os.path.join(C.RAW_IMG, inv[r['image_id']])).convert('RGB')).copy()
        x0, y0, x1, y1 = STAMP
        im[y0:y1, x0:x1] = 0
        im[:CORNER[3], :CORNER[2]] = 0
        before = Image.fromarray(im).resize((715, 475))
        after = Image.open(C.prep_path(r['image_id'])).resize((475, 475))
        canvas = Image.new('RGB', (715 + 475 + 10, 475), 'white')
        canvas.paste(before, (0, 0))
        canvas.paste(after, (725, 0))
        canvas.save(os.path.join(od, f"example_{r['image_id']}_stage{r['stage']}.jpg"), quality=90)
    return [r['image_id'] for r in pick]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=40)
    a = ap.parse_args()
    t0 = C.now()
    os.makedirs(C.PREP, exist_ok=True)
    img_s, _ = C.serials()
    jobs = [(f, img_s[f]) for f in C.raw_images()]
    with Pool(a.procs) as p:
        qc = p.map(one, jobs, chunksize=16)
    C.write_csv(os.path.join(C.OUT, 'task4', 'prep_qc.csv'), qc)
    ex = examples(img_s)
    info = dict(start=t0, end=C.now(), n=len(qc), stamp_box=STAMP, corner_box=CORNER, rvsize=RVSIZE, rvsize_sha256=C.sha(RVSIZE),
                script_sha256=C.sha(os.path.abspath(__file__)), examples=ex, out_dir=C.PREP)
    json.dump(info, open(os.path.join(C.OUT, 'task4', 'prep_manifest.json'), 'w'), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()
