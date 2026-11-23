"""E21 shared pieces: paths, anonymous serials, label parsing and the ICDR-stage / exclusion rules.

Original NMC files ($DR_OUT/NMC_anonymised) are only read. No hospital pseudonym (6-hex patient code,
"<code>-<number>.jpg" names) is written to any result: patients get P#### and images I##### serials, assigned in
sorted order of the original names, so the mapping is recomputed from the originals and never stored.
"""
import os as _os  # release: path settings (see README, Paths)
PROJ_ROOT = _os.environ.get('DR_PROJ', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
import csv
import hashlib
import os
import re
import time

RAW = DR_OUT + '/NMC_anonymised'
RAW_IMG = os.path.join(RAW, 'images')
RAW_CSV = os.path.join(RAW, 'final_label.csv')
RAW_TXT = os.path.join(RAW, 'nmc_label')
OUT = DR_OUT + '/analyses/E21'
PREP = os.path.join(OUT, 'prep512')            # GDRBench-format images, anonymous names
SPLIT_SEED = 20261007

# lesion codes (definition given with the request)
CODE_NAME = {0: '정상', 1: '출혈', 2: '미세동맥류', 3: '삼출물', 4: '면화반', 5: '유리체 출혈', 6: '망막앞 출혈',
             7: '망막 위축', 8: '레이저 흉터', 9: '매체 혼탁', 10: '영상 결함'}
DR_CODES = {1, 2, 3, 4, 5, 6}
REFER_CODES = {1, 3, 4, 5, 6}
PDR_CODES = {5, 6}
SETS = ['main', 'sens1', 'sens2']
SET_NAME = {'main': '주분석', 'sens1': '민감도 1 (화질 9·10 포함)', 'sens2': '민감도 2 (위축 7 제외)'}
REASONS = ['no_label', 'file_corrupt', 'invalid_code', 'zero_with_lesion', 'laser', 'quality', 'atrophy']
REASON_NAME = {'no_label': '라벨 없음(CSV에 없음)', 'file_corrupt': '파일 손상', 'invalid_code': '잘못된 코드',
               'zero_with_lesion': '0과 병변(1–8) 동시', 'laser': '레이저 흉터(8)', 'quality': '매체 혼탁·영상 결함(9·10)',
               'atrophy': '망막 위축(7)'}
# Original file names of images that fail a full JPEG decode (one per line), kept with the private NMC data:
# they contain the hospital pseudonym, so they are not written in the code.
_CORRUPT_TXT = os.path.join(RAW, 'corrupt_files.txt')
CORRUPT = set(open(_CORRUPT_TXT).read().split()) if os.path.exists(_CORRUPT_TXT) else set()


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
    """-> (img_serial {raw name: 'I#####'}, pat_serial {raw code: 'P####'}) in sorted raw order; memory only."""
    imgs = raw_images()
    pats = sorted({f.split('-')[0] for f in imgs})
    ps = {p: f'P{i + 1:04d}' for i, p in enumerate(pats)}
    return {f: f'I{i + 1:05d}' for i, f in enumerate(imgs)}, ps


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
            key = f'{t[1]}-{t[0]}.jpg' if len(t) > 1 else f'?{f}'
            out.setdefault(key, []).append(t)
    return out


def txt_codes(fields):
    return {int(x) for v in fields[2:] for x in re.findall(r'\d+', v) if v.strip() not in ('M', 'F')}
