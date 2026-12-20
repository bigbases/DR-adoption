"""
Set up Retinal-Lesions dataset in GDRBench format.

Creates:
  - GDRBench/images/RETLESION/{grade_folder}/{image} (symlinks)
  - GDRBench/splits/RETLESION_train.txt (clean labels)
  - GDRBench/splits/RETLESION_noisy_train.txt (original kaggle labels)

Usage:
    python data_prep/retinal_lesions.py
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import os, csv, shutil
from pathlib import Path

PROJ = PROJ_ROOT
SRC_DIR = os.path.join(PROJ, 'datasets/_downloads/retinal_lesions_raw/retinal-lesions-v20191227/retinal-lesions-v20191227')
DST_ROOT = os.path.join(PROJ, 'datasets/GDRBench')

GRADE_FOLDERS = {0: 'nodr', 1: 'mild_npdr', 2: 'moderate_npdr', 3: 'severe_npdr', 4: 'pdr'}

def main():
    csv_path = os.path.join(SRC_DIR, 'dr_grades.csv')
    img_dir = os.path.join(SRC_DIR, 'images_896x896')

    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    print(f'Total samples: {len(rows)}')

    for grade_name in GRADE_FOLDERS.values():
        os.makedirs(os.path.join(DST_ROOT, 'images', 'RETLESION', grade_name), exist_ok=True)

    clean_lines = []
    noisy_lines = []
    missing = 0

    for r in rows:
        img_id = r['image id']
        kaggle_label = int(r['kaggle label'])
        clean_label = int(r['our label'])

        img_file = f'{img_id}.jpg'
        src_path = os.path.join(img_dir, img_file)
        if not os.path.exists(src_path):
            missing += 1
            continue

        clean_folder = GRADE_FOLDERS[clean_label]
        dst_path = os.path.join(DST_ROOT, 'images', 'RETLESION', clean_folder, img_file)

        if not os.path.exists(dst_path):
            os.symlink(os.path.abspath(src_path), dst_path)

        rel_path = f'RETLESION/{clean_folder}/{img_file}'
        clean_lines.append(f'{rel_path} {clean_label}')
        noisy_lines.append(f'{rel_path} {kaggle_label}')

    splits_dir = os.path.join(DST_ROOT, 'splits')
    with open(os.path.join(splits_dir, 'RETLESION_train.txt'), 'w') as f:
        f.write('\n'.join(sorted(clean_lines)) + '\n')
    with open(os.path.join(splits_dir, 'RETLESION_noisy_train.txt'), 'w') as f:
        f.write('\n'.join(sorted(noisy_lines)) + '\n')

    print(f'Created {len(clean_lines)} entries, {missing} missing images')
    print(f'Splits: RETLESION_train.txt (clean), RETLESION_noisy_train.txt (noisy)')

    from collections import Counter
    mismatch = sum(1 for r in rows if r['kaggle label'] != r['our label'])
    print(f'Mismatch rate: {mismatch}/{len(rows)} ({mismatch/len(rows)*100:.1f}%)')

if __name__ == '__main__':
    main()
