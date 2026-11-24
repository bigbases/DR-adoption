"""nmc tasks 1-2: label cleaning (final_label.csv is the reference; txt only for comparison), exclusion rules,
ICDR front stages, distributions and code-combination tables. CPU only. Writes OUT/task1, OUT/task2.

  python data_prep/nmc_labels.py
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import collections
import json
import os
import re
import sys

import nmc_common as C  # noqa: E402


def txt_layout(t):
    """Layout of one txt row: sex column and code columns (expected: sex col 6, codes col 7 only)."""
    sex = [i for i, v in enumerate(t) if v.strip() in ('M', 'F')]
    code = [i for i, v in enumerate(t) if i >= 2 and v.strip() not in ('M', 'F') and re.search(r'\d', v)]
    return sex, code


def main():
    t0 = C.now()
    img_s, pat_s = C.serials()
    lab = C.read_csv_labels()
    txt = C.read_txt_rows()
    imgs = C.raw_images()
    in_folder = set(imgs)
    O1, O2 = os.path.join(C.OUT, 'task1'), os.path.join(C.OUT, 'task2')
    info = dict(start=t0, csv_sha256=C.sha(C.RAW_CSV), n_jpg=len(imgs), n_patients_folder=len(pat_s),
                n_csv=len(lab), n_csv_patients=len({k.split('-')[0] for k in lab}),
                csv_not_in_folder=len(set(lab) - in_folder))

    # ---------------- txt vs csv
    cmp_rows, n_shift, n_multi, layouts = [], 0, 0, collections.Counter()
    cat = collections.Counter()
    for f in imgs:
        rows = txt.get(f)
        if rows:
            for t in rows:
                sex, code = txt_layout(t)
                layouts[(tuple(sex), tuple(code))] += 1
        if f not in lab:
            if rows and any(C.txt_codes(t) for t in rows):
                cat['txt only (not in CSV)'] += 1
            continue
        csv_codes, ok = C.parse_label(lab[f])
        if not rows:
            cat['no txt row'] += 1
            cmp_rows.append(dict(image_id=img_s[f], csv_label=lab[f], txt_fields='', category='no txt row'))
            continue
        t = rows[0]
        sex, code = txt_layout(t)
        shifted = sex != [6] or code != [7]
        multi = len(code) >= 2
        n_shift += shifted
        n_multi += multi
        tc = C.txt_codes(t)
        last = {int(x) for x in re.findall(r'\d+', t[code[-1]])} if code else set()
        if not ok:
            c = 'invalid code (CSV)'
        elif csv_codes == tc:
            c = 'same'
        elif multi and csv_codes == last:
            c = 'differs: CSV uses only the last txt code field'
        else:
            c = 'differs: other'
        cat[c] += 1
        if c != 'same' or shifted or len(rows) > 1:
            cmp_rows.append(dict(image_id=img_s[f], csv_label=lab[f],
                                 txt_fields=' | '.join(v.strip() for v in t[6:] if v.strip()),
                                 txt_code_columns=';'.join(map(str, code)), txt_sex_column=';'.join(map(str, sex)),
                                 shifted=shifted, multi_code_fields=multi, n_txt_rows=len(rows), category=c))
    C.write_csv(os.path.join(O1, 'csv_vs_txt.csv'), cmp_rows)
    C.write_csv(os.path.join(O1, 'txt_layouts.csv'),
                [dict(sex_column=';'.join(map(str, k[0])) or 'none', code_columns=';'.join(map(str, k[1])) or 'none',
                      n_rows=v) for k, v in layouts.most_common()])
    info['csv_vs_txt'] = dict(cat)
    info['csv_images_txt_shifted'] = int(n_shift)
    info['csv_images_txt_multi_code_fields'] = int(n_multi)
    info['txt_rows_total'] = int(sum(layouts.values()))
    info['txt_rows_layout_not_sex6_code7'] = int(sum(v for k, v in layouts.items() if k != ((6,), (7,))))

    # ---------------- per-image table
    rows = []
    for f in imgs:
        r = C.classify(f, lab.get(f))
        rows.append(dict(image_id=img_s[f], patient_serial=pat_s[f.split('-')[0]],
                         csv_label=lab.get(f, ''), **r))
    keys = ['image_id', 'patient_serial', 'csv_label', 'stage', 'pdr', 'has7', 'has8', 'has9_10'] + \
           [f'reason_{s}' for s in C.SETS] + [f'in_{s}' for s in C.SETS]
    C.write_csv(os.path.join(O1, 'images.csv'), rows, keys)
    C.write_csv(os.path.join(O1, 'invalid_codes.csv'),
                [dict(image_id=r['image_id'], patient_serial=r['patient_serial'], csv_label=r['csv_label'])
                 for r in rows if r['reason_main'] == 'invalid_code'])

    # exclusion counts: first reason (sequential) and any-flag (overlapping), images and patients
    labelled = [r for r in rows if r['csv_label'] != '']
    ex = []
    for s in C.SETS:
        for reason in C.REASONS:
            sel = [r for r in rows if r[f'reason_{s}'] == reason]
            ex.append(dict(set=s, rule=C.REASON_NAME[reason], n_images=len(sel),
                           n_patients=len({r['patient_serial'] for r in sel})))
        inc = [r for r in rows if r[f'in_{s}']]
        ex.append(dict(set=s, rule='included', n_images=len(inc), n_patients=len({r['patient_serial'] for r in inc})))
    flags = []
    for name, fn in [('invalid code', lambda r: not C.parse_label(r['csv_label'])[1]),
                     ('0 together with lesion (1-8)', lambda r: C.parse_label(r['csv_label'])[1] and 0 in C.parse_label(r['csv_label'])[0]
                      and bool(C.parse_label(r['csv_label'])[0] & set(range(1, 9)))),
                     ('0 with 9/10 only', lambda r: (lambda c, ok: ok and 0 in c and bool(c & {9, 10}) and not c & set(range(1, 9)))(
                         *C.parse_label(r['csv_label']))),
                     ('has 8', lambda r: r['has8']), ('has 9 or 10', lambda r: r['has9_10']),
                     ('has 7', lambda r: r['has7']), ('has 5 or 6 (PDR signs)', lambda r: r['pdr'])]:
        sel = [r for r in labelled if fn(r)]
        flags.append(dict(flag=name, n_images=len(sel), n_patients=len({r['patient_serial'] for r in sel})))
    C.write_csv(os.path.join(O1, 'exclusions.csv'), ex)
    C.write_csv(os.path.join(O1, 'flags_overlapping.csv'), flags)

    # ---------------- task 2: stage distributions and combos
    dist, combos = [], []
    for s in C.SETS:
        inc = [r for r in rows if r[f'in_{s}']]
        img_n = collections.Counter(r['stage'] for r in inc)
        pmax = {}
        for r in inc:
            pmax[r['patient_serial']] = max(pmax.get(r['patient_serial'], -1), r['stage'])
        pat_n = collections.Counter(pmax.values())
        for st in (0, 1, 2):
            dist.append(dict(set=s, stage=st, n_images=img_n[st], n_patients_max_stage=pat_n[st]))
        dist.append(dict(set=s, stage='total', n_images=len(inc), n_patients_max_stage=len(pmax)))
        dist.append(dict(set=s, stage='PDR signs (5, 6; descriptive)', n_images=sum(r['pdr'] for r in inc),
                         n_patients_max_stage=len({r['patient_serial'] for r in inc if r['pdr']})))
        cc = collections.Counter(','.join(map(str, sorted(C.parse_label(r['csv_label'])[0]))) for r in inc)
        for rank, (k, v) in enumerate(cc.most_common(20), 1):
            st = C.stage_of({int(x) for x in k.split(',')})
            combos.append(dict(set=s, rank=rank, codes=k,
                               names='+'.join(C.CODE_NAME[int(x)] for x in k.split(',')), stage=st, n_images=v))
        info[f'n_combos_{s}'] = len(cc)
    C.write_csv(os.path.join(O2, 'stage_distribution.csv'), dist)
    C.write_csv(os.path.join(O2, 'code_combinations_top20.csv'), combos)

    # impact of the csv-took-last-field cases on stage / inclusion (txt union as alternative reading)
    imp = collections.Counter()
    for f in imgs:
        if f not in lab or f not in txt:
            continue
        t = txt[f][0]
        sex, code = txt_layout(t)
        if len(code) < 2:
            continue
        a = C.classify(f, lab[f])
        b = C.classify(f, ','.join(map(str, sorted(C.txt_codes(t)))))
        for s in C.SETS:
            key = (s, 'included' if a[f'in_{s}'] else 'excluded', 'included' if b[f'in_{s}'] else 'excluded',
                   a['stage'] if a[f'in_{s}'] else '-', b['stage'] if b[f'in_{s}'] else '-')
            imp[key] += 1
    C.write_csv(os.path.join(O1, 'multi_field_impact.csv'),
                [dict(set=k[0], csv_inclusion=k[1], txt_union_inclusion=k[2], csv_stage=k[3], txt_union_stage=k[4],
                      n_images=v) for k, v in sorted(imp.items(), key=lambda x: (x[0][0], -x[1]))])
    info['end'] = C.now()
    info['script_sha256'] = C.sha(os.path.abspath(__file__))
    json.dump(info, open(os.path.join(O1, 'manifest.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
