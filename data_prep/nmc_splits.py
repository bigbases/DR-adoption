"""nmc task 3: 20 patient-level half/half splits (calibration 'cal' / evaluation 'eval'), stratified by the
patient's maximum stage. No performance is computed. CPU only. Writes OUT/task3.

Patients = the 316 patients of final_label.csv (so the same split serves the main and sensitivity sets).
Stratum = maximum main-set stage (0/1/2); patients without a main-set image: 'S1:<max sens1 stage>' if they have a
sens1 image, else 'none'. Within a stratum the patients (sorted by serial) are permuted with
numpy default_rng([20261007, 21, split]); the first floor(n/2) go to cal, plus one more when n is odd and a
coin from the same generator is 1.

  python data_prep/nmc_splits.py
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
import sys

import numpy as np

import nmc_common as C  # noqa: E402

N_SPLIT = 20


def main():
    t0 = C.now()
    O = os.path.join(C.OUT, 'task3')
    rows = list(csv.DictReader(open(os.path.join(C.OUT, 'task1', 'images.csv'))))
    rows = [r for r in rows if r['csv_label'] != '']
    pats = sorted({r['patient_serial'] for r in rows})
    best = {s: {} for s in C.SETS}
    for r in rows:
        for s in C.SETS:
            if r[f'in_{s}'] == 'True':
                p = r['patient_serial']
                best[s][p] = max(best[s].get(p, -1), int(r['stage']))
    stratum = {p: (str(best['main'][p]) if p in best['main'] else
                   f"S1:{best['sens1'][p]}" if p in best['sens1'] else 'none') for p in pats}
    assign = {p: [] for p in pats}
    for k in range(N_SPLIT):
        rng = np.random.default_rng([C.SPLIT_SEED, 21, k])
        for st in sorted(set(stratum.values())):
            members = sorted(p for p in pats if stratum[p] == st)
            perm = rng.permutation(len(members))
            n_cal = len(members) // 2 + (int(rng.integers(2)) if len(members) % 2 else 0)
            cal = {members[i] for i in perm[:n_cal]}
            for p in members:
                assign[p].append('cal' if p in cal else 'eval')
    out = [dict(patient_serial=p, stratum=stratum[p], **{f's{k:02d}': assign[p][k] for k in range(N_SPLIT)})
           for p in pats]
    path = os.path.join(O, 'splits.csv')
    C.write_csv(path, out)
    # summary per split x part x set x stage (images and patients)
    summ = []
    for k in range(N_SPLIT):
        part = {p: assign[p][k] for p in pats}
        for s in C.SETS:
            inc = [r for r in rows if r[f'in_{s}'] == 'True']
            for half in ('cal', 'eval'):
                sel = [r for r in inc if part[r['patient_serial']] == half]
                n = collections.Counter(int(r['stage']) for r in sel)
                pm = {}
                for r in sel:
                    pm[r['patient_serial']] = max(pm.get(r['patient_serial'], -1), int(r['stage']))
                pn = collections.Counter(pm.values())
                summ.append(dict(split=f's{k:02d}', set=s, part=half,
                                 **{f'img_stage{st}': n[st] for st in (0, 1, 2)}, img_total=len(sel),
                                 **{f'pat_max{st}': pn[st] for st in (0, 1, 2)}, pat_total=len(pm)))
    C.write_csv(os.path.join(O, 'split_summary.csv'), summ)
    info = dict(start=t0, end=C.now(), n_patients=len(pats), n_splits=N_SPLIT,
                seed_rule='numpy default_rng([20261007, 21, split]); strata in sorted order; per stratum permutation '
                          'then (odd n) one coin', strata=dict(collections.Counter(stratum.values())),
                splits_sha256=C.sha(path), script_sha256=C.sha(os.path.abspath(__file__)),
                images_csv_sha256=C.sha(os.path.join(C.OUT, 'task1', 'images.csv')))
    json.dump(info, open(os.path.join(O, 'manifest.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
