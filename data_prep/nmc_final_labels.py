"""nmc stage 2, task 0: final NMC labels and analysis sets (no performance). CPU only.

- 237 images where final_label.csv kept only the last txt code field: codes = CSV codes + the lesion codes of the
  txt code fields before it (first field(s)). The other 35 CSV/txt differences follow the CSV (listed only).
- Rules of stage 1 (nmc_common.classify) applied to the corrected codes.
- Sets: main (stage-1 rules), sens1 (quality codes 9/10 kept), sens3 = main without stage-2 images that have no
  microaneurysm (code 2 absent).
Writes OUT/stage2/task0/images_final.csv, corrected_237.csv, other_35.csv, counts.csv, manifest.json.

  python data_prep/nmc_final_labels.py
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import collections
import csv
import json
import os
import re
import sys

import nmc_common as C  # noqa: E402

S2 = os.path.join(C.OUT, 'stage2')
SETS2 = ['main', 'sens1', 'sens3']


def codes_str(c):
    return ','.join(map(str, sorted(c)))


def final_table():
    img_s, pat_s = C.serials()
    lab = C.read_csv_labels()
    txt = C.read_txt_rows()
    rows, corr, other = [], [], []
    for f in C.raw_images():
        label, how = lab.get(f), ''
        if label is not None and f in txt:
            t = txt[f][0]
            code_cols = [i for i, v in enumerate(t) if i >= 2 and v.strip() not in ('M', 'F') and re.search(r'\d', v)]
            csv_codes, ok = C.parse_label(label)
            last = {int(x) for x in re.findall(r'\d+', t[code_cols[-1]])} if code_cols else set()
            tc = C.txt_codes(t)
            if ok and len(code_cols) >= 2 and csv_codes == last and csv_codes != tc:
                earlier = set().union(*[{int(x) for x in re.findall(r'\d+', t[i])} for i in code_cols[:-1]])
                new = csv_codes | earlier
                corr.append(dict(image_id=img_s[f], patient_serial=pat_s[f.split('-')[0]], csv_label=label,
                                 txt_first_fields=' | '.join(t[i].strip() for i in code_cols[:-1]),
                                 corrected=codes_str(new)))
                label, how = codes_str(new), 'first txt field merged'
            elif ok and csv_codes != tc:
                other.append(dict(image_id=img_s[f], patient_serial=pat_s[f.split('-')[0]], csv_label=label,
                                  txt_codes=codes_str(tc)))
        r = C.classify(f, label)
        codes, ok = C.parse_label(label) if label is not None else (set(), False)
        no_ma_stage2 = r['stage'] == 2 and 2 not in codes
        reason3 = r['reason_main'] or ('no_ma_stage2' if no_ma_stage2 else '')
        rows.append(dict(image_id=img_s[f], patient_serial=pat_s[f.split('-')[0]], label=label or '',
                         correction=how, stage=r['stage'], pdr=r['pdr'], no_ma_stage2=no_ma_stage2,
                         reason_main=r['reason_main'], reason_sens1=r['reason_sens1'], reason_sens3=reason3,
                         in_main=r['in_main'], in_sens1=r['in_sens1'], in_sens3=reason3 == ''))
    return rows, corr, other


def main():
    t0 = C.now()
    O = os.path.join(S2, 'task0')
    rows, corr, other = final_table()
    C.write_csv(os.path.join(O, 'images_final.csv'), rows)
    C.write_csv(os.path.join(O, 'corrected_237.csv'), corr)
    C.write_csv(os.path.join(O, 'other_35.csv'), other)
    cnt = []
    for s in SETS2:
        inc = [r for r in rows if r[f'in_{s}']]
        for st in (0, 1, 2):
            sel = [r for r in inc if r['stage'] == st]
            cnt.append(dict(set=s, stage=st, n_images=len(sel), n_patients_with_stage=len({r['patient_serial'] for r in sel})))
        cnt.append(dict(set=s, stage='total', n_images=len(inc), n_patients_with_stage=len({r['patient_serial'] for r in inc})))
    C.write_csv(os.path.join(O, 'counts.csv'), cnt)
    ex = collections.Counter((s, r[f'reason_{s}']) for r in rows for s in SETS2)
    # stage-1 vs final, per set
    s1 = {r['image_id']: r for r in csv.DictReader(open(os.path.join(C.OUT, 'task1', 'images.csv')))}
    chg = collections.Counter()
    for r in rows:
        a = s1[r['image_id']]
        for s, s_old in (('main', 'main'), ('sens1', 'sens1')):
            old = (a[f'in_{s_old}'] == 'True', int(a['stage']))
            new = (r[f'in_{s}'], r['stage'])
            if old != new:
                chg[(s, f"{'included' if old[0] else 'excluded'}/{old[1]}", f"{'included' if new[0] else 'excluded'}/{new[1]}")] += 1
    info = dict(start=t0, end=C.now(), n_corrected=len(corr), n_other_differences=len(other),
                exclusions={f'{s}:{k or "included"}': v for (s, k), v in sorted(ex.items())},
                changes_vs_stage1={f'{a}: {b} -> {c}': v for (a, b, c), v in chg.items()},
                no_ma_stage2_main_stage1_rule=sum(1 for r in rows if r['in_main'] and r['no_ma_stage2']),
                images_final_sha256=C.sha(os.path.join(O, 'images_final.csv')),
                script_sha256=C.sha(os.path.abspath(__file__)))
    json.dump(info, open(os.path.join(O, 'manifest.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(info, indent=1, ensure_ascii=False))
    for c in cnt:
        print(c)


if __name__ == '__main__':
    main()
