"""nmc shared pieces: paths, anonymous serials, label parsing and the ICDR-stage / exclusion rules.

Original NMC files ($DR_OUT/NMC_anonymised) are only read. Hospital file names are handled only by an identifier
module kept with the private NMC data ($DR_OUT/NMC_anonymised/nmc_ids.py, not distributed), which gives every image
an I##### serial and every patient a P#### serial. Only these serials are used and written by the code here.
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import csv
import hashlib
import importlib.util
import os
import re
import time

RAW = DR_OUT + '/NMC_anonymised'
RAW_IMG = os.path.join(RAW, 'images')
RAW_CSV = os.path.join(RAW, 'final_label.csv')
RAW_TXT = os.path.join(RAW, 'nmc_label')
OUT = DR_OUT + '/results/nmc'
PREP = os.path.join(OUT, 'prep512')            # GDRBench-format images, anonymous names
SPLIT_SEED = 20261007

# lesion codes
CODE_NAME = {0: 'normal', 1: 'haemorrhage', 2: 'microaneurysm', 3: 'exudate', 4: 'cotton-wool spot', 5: 'vitreous haemorrhage', 6: 'preretinal haemorrhage',
             7: 'retinal atrophy', 8: 'laser scar', 9: 'media opacity', 10: 'image defect'}
DR_CODES = {1, 2, 3, 4, 5, 6}
REFER_CODES = {1, 3, 4, 5, 6}
PDR_CODES = {5, 6}
SETS = ['main', 'sens1', 'sens2']
SET_NAME = {'main': 'main', 'sens1': 'sensitivity 1 (quality codes 9, 10 kept)', 'sens2': 'sensitivity 2 (atrophy 7 excluded)'}
REASONS = ['no_label', 'file_corrupt', 'invalid_code', 'zero_with_lesion', 'laser', 'quality', 'atrophy']
REASON_NAME = {'no_label': 'no label (not in CSV)', 'file_corrupt': 'corrupt file', 'invalid_code': 'invalid code',
               'zero_with_lesion': '0 together with lesion (1-8)', 'laser': 'laser scar (8)', 'quality': 'media opacity or image defect (9, 10)',
               'atrophy': 'retinal atrophy (7)'}
_IDS_PY = os.path.join(RAW, 'nmc_ids.py')
_IDS = None


def _ids():
    """Identifier module kept with the private NMC data (not distributed)."""
    global _IDS
    if _IDS is None:
        if not os.path.exists(_IDS_PY):
            raise FileNotFoundError(f'{_IDS_PY} not found: it is kept with the private NMC data')
        spec = importlib.util.spec_from_file_location('nmc_ids', _IDS_PY)
        _IDS = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_IDS)
    return _IDS


# images that fail a full JPEG decode (listed with the private NMC data)
CORRUPT = _ids().corrupt_names(RAW) if os.path.exists(_IDS_PY) else set()


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S %Z')


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def write_csv(path, rows, keys=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = keys or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ anonymous serials
def raw_images():
    return sorted(f for f in os.listdir(RAW_IMG) if f.endswith('.jpg'))


def serials():
    """-> (img_serial {raw name: 'I#####'}, pat_serial {patient: 'P####'}); memory only."""
    return _ids().serials(raw_images())


def patient_of(raw_name):
    """Key of pat_serial for one original image."""
    return _ids().patient_of(raw_name)


def is_patient_code(value):
    return os.path.exists(_IDS_PY) and _ids().is_patient_code(value)


def prep_path(img_serial):
    return os.path.join(PREP, f'NMC_{img_serial}.png')


# ------------------------------------------------------------------ labels
def parse_label(s):
    """CSV label string -> (set of codes, valid). Valid = comma-separated integers 0..10, no empty token."""
    toks = [t.strip() for t in s.split(',')]
    ok = all(t.isdigit() and int(t) <= 10 for t in toks)
    return ({int(t) for t in toks if t.isdigit()} if ok else set()), ok


def stage_of(codes):
    """ICDR front stages from lesion presence: 0 none, 1 microaneurysm only, 2 = 2 or more (refer)."""
    dr = codes & DR_CODES
    if not dr:
        return 0
    return 1 if dr == {2} else 2


def classify(raw_name, label):
    """-> dict(stage, pdr, reason_<set>, in_<set>) for one image. label None = not in final_label.csv."""
    r = dict(stage=-1, pdr=False, has7=False, has8=False, has9_10=False)
    first = None
    if label is None:
        first = 'no_label'
    elif raw_name in CORRUPT:
        first = 'file_corrupt'
    if label is not None:
        codes, ok = parse_label(label)
        if not ok:
            first = first or 'invalid_code'
        else:
            r.update(stage=stage_of(codes), pdr=bool(codes & PDR_CODES), has7=7 in codes, has8=8 in codes,
                     has9_10=bool(codes & {9, 10}))
            if 0 in codes and codes & set(range(1, 9)):
                first = first or 'zero_with_lesion'
            elif 8 in codes:
                first = first or 'laser'
    base = first   # reasons shared by all three sets
    q = 'quality' if (base is None and r['has9_10']) else None
    a = 'atrophy' if (base is None and q is None and r['has7']) else None
    r['reason_main'] = base or q or ''
    r['reason_sens1'] = base or ''
    r['reason_sens2'] = base or q or a or ''
    for s in SETS:
        r[f'in_{s}'] = r[f'reason_{s}'] == ''
    return r


def read_csv_labels():
    """-> {raw image name: label string} from final_label.csv (the reference file)."""
    return {row['image']: row['label'] for row in csv.DictReader(open(RAW_CSV))}


def read_txt_rows():
    """nmc_label/*.txt (comparison only) -> {raw image name: [list of tab fields per row]}"""
    out = {}
    for f in sorted(os.listdir(RAW_TXT)):
        for line in open(os.path.join(RAW_TXT, f), encoding='utf-8', errors='replace'):
            line = line.rstrip('\r\n')
            if not line.strip():
                continue
            t = line.split('\t')
            key = _ids().txt_key(t, f)
            out.setdefault(key, []).append(t)
    return out


def txt_codes(fields):
    return {int(x) for v in fields[2:] for x in re.findall(r'\d+', v) if v.strip() not in ('M', 'F')}
