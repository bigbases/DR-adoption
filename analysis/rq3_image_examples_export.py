"""image_examples export (no new analysis): the values and images already used in the image_examples figures, as files.
Same models, split, draws and thresholds (image_examples functions recomputed deterministically and checked against
case_points.csv / selected_examples.csv). Writes $DR_OUT/results/image_examples/export/ (existing image_examples files untouched);
NMC serial -> original file map is written only to $DR_OUT/NMC_private/ (mode 600, not exported).

  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      python analysis/rq3_image_examples_export.py
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import csv
import glob
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
import rq3_image_examples as F  # noqa: E402
import nmc_images as PREP  # noqa: E402  (GDRBench rvsize code as used in nmc/lesion_releases)

image_examples = F.OUT
EX = os.path.join(image_examples, 'export')
PRIV = DR_OUT + '/NMC_private'
RL_RAW = PROJ_ROOT + '/datasets/_downloads/retinal_lesions_raw/retinal-lesions-v20191227/retinal-lesions-v20191227'
OVERLAY = [('microaneurysm', '#e5484d'), ('retinal_hemorrhage', '#8e4ec6'), ('hard_exudate', '#f5a623'),
           ('cotton_wool_spots', '#2a78d6'), ('neovascularization', '#1baf7a'), ('fibrous_proliferation', '#6b6a64')]
ALPHA = 0.6
SLUG = {'correct referral': 'correct_referral', 'missed: HE only': 'missed_HE_only', 'missed: EX only': 'missed_EX_only',
        'missed: CWS only': 'missed_CWS_only', 'false referral': 'false_referral',
        'fixed by backbone retraining': 'fixed_by_backbone', 'newly missed after retraining': 'newly_missed'}
N_CAND = 4


def rd(p):
    return list(csv.DictReader(open(p)))


def cells_of(s):
    ev, pos, cats, lk = s['ev'], s['pos'], s['cats'], s['locked']
    ft = np.zeros(len(pos), bool)
    fts = np.full(len(pos), np.nan)
    fts[ev] = s['ft']
    ft[ev] = s['ft'] >= s['ft_t']
    E = s['E']
    cells = [('correct referral', ev[pos[ev] & lk[ev]], E, 2)]
    for c in F.SINGLE:
        cells.append((f'missed: {F.CAT_EN[c]}', ev[pos[ev] & ~lk[ev] & (cats[ev] == c)], E, 1))
    cells += [('false referral', ev[~pos[ev] & lk[ev]], E, 2),
              ('fixed by backbone retraining', ev[pos[ev] & ~lk[ev] & ft[ev]], fts, 2),
              ('newly missed after retraining', ev[pos[ev] & lk[ev] & ~ft[ev]], fts, 2)]
    return cells, ft, fts


def rl_overlay(iid, base512):
    ns = PREP.rv()
    img = ns['imread'](os.path.join(RL_RAW, 'images_896x896', iid + '.jpg'))
    _, borders, _ = ns['process_without_gb'](img.copy())
    out = np.asarray(base512, np.float64).copy()
    present = []
    for les, hexc in OVERLAY:
        p = os.path.join(RL_RAW, 'lesion_segs_896x896', iid, les + '.png')
        if not os.path.exists(p):
            continue
        m = (np.asarray(Image.open(p).convert('L')) > 0).astype(np.uint8)
        m, _ = ns['remove_back_area'](m, border=borders[0])
        m, _ = ns['supplemental_black_area'](m, border=borders[1])
        m = np.asarray(Image.fromarray(m * 255).resize((512, 512), Image.NEAREST)) > 0
        if not m.any():
            continue
        rgb = np.array([int(hexc[i:i + 2], 16) for i in (1, 3, 5)], np.float64)
        out[m] = (1 - ALPHA) * out[m] + ALPHA * rgb
        present.append(les)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8)), present


def main():
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        assert os.environ.get(v) == '1', v
    assert not os.path.exists(EX), 'export already exists'
    os.makedirs(os.path.join(EX, 'examples'))
    src, _, _ = F.nmc_model()
    sites = {'APTOS': F.site_public('APTOS'), 'RLDR': F.site_public('RLDR'), 'NMC': F.site_nmc(src)}
    sd = F.NMCA.build_set('main', F.NMCA.G['data'])          # same order as site_nmc arrays (main set)
    assert np.array_equal(F.NMCA.G['data']['image_id'][sd['idx']], sites['NMC']['ids'])
    sites['NMC']['pats'] = sd['pats']
    # ---- 1. per-image scores (split 0 evaluation images)
    for name, s in sites.items():
        ev = s['ev']
        rows = []
        _, ft, fts = cells_of(s)
        for j, i in enumerate(ev):
            r = dict(image=str(s['ids'][i]), **{s['grade_name']: int(s['y'][i])}, referable=bool(s['pos'][i]))
            if name == 'NMC':
                r['patient'] = str(s['pats'][i])
            r.update(lesion_combination=F.CAT_EN[s['cats'][i]] if s['cats'][i] >= 0 else '',
                     received_E=float(s['E'][i]), received_refer=bool(s['locked'][i]),
                     lastlayer_score=float(s['ll'][j]), backbone_score=float(s['ft'][j]))
            rows.append(r)
        F.NMC.write_csv(os.path.join(EX, f'scores_{name}.csv'), rows)
    # ---- 2. thresholds and operating points (checked against case_points.csv)
    cp = [r for r in rd(os.path.join(image_examples, 'case_points.csv')) if r['kind'] == 'operating_point']
    th = []
    for name, s in sites.items():
        ev, pos = s['ev'], s['pos'][s['ev']]
        pts = [('received', s['locked'][ev], ''), ('midpoint', s['m2ref'][ev], s['tau12']),
               ('T0', s['P2'][ev] >= s['t0'], s['t0']), ('last-layer', s['ll'] >= s['ll_t'], s['ll_t']),
               ('backbone', s['ft'] >= s['ft_t'], s['ft_t'])]
        for m, ref, thr in pts:
            se, sp = F.sens_spec(ref, pos)
            old = [r for r in cp if r['site'] == name and r['method'] == m][0]
            assert abs(float(old['sens']) - se) < 1e-12 and abs(float(old['spec']) - sp) < 1e-12, (name, m)
            th.append(dict(site=name, model=s['model'], method=m,
                           score={'received': 'predicted grade >= 2', 'midpoint': 'E[y]', 'T0': 'P(grade>=2)',
                                  'last-layer': 'last-layer probability', 'backbone': 'backbone probability'}[m],
                           threshold=thr, sensitivity=se, specificity=sp, midpoint_tau12_for_distribution=s['tau12']))
    F.NMC.write_csv(os.path.join(EX, 'thresholds.csv'), th)
    # ---- 3. example images (selected = image_examples ranks; candidates = next N_CAND ranks)
    sel_old = [r for r in rd(os.path.join(image_examples, 'selected_examples.csv')) if r['image']]
    sel, cand, idmap = [], [], []
    from nmc_common import serials
    inv = None
    for name in ('NMC', 'RLDR'):
        s = sites[name]
        cells, ft, fts = cells_of(s)
        lookup = dict(zip(map(str, s['ids']), s['paths']))
        for cname, idx, sc, k in cells:
            ranked = F.pick(list(idx), sc, len(idx))
            chosen = ranked[:k]
            assert [str(s['ids'][i]) for i in chosen] == [r['image'] for r in sel_old if r['site'] == name and r['cell'] == cname]
            for rank, i in enumerate(ranked[:k + N_CAND], 1):
                iid = str(s['ids'][i])
                fn = f'{name}_{SLUG[cname]}_{rank}.png'
                Image.open(lookup[iid]).convert('RGB').resize((512, 512)).save(os.path.join(EX, 'examples', fn))
                row = dict(site=name, cell=cname, rank=rank, file=fn, image=iid, grade_or_stage=int(s['y'][i]),
                           lesion_combination=F.CAT_EN[s['cats'][i]] if s['cats'][i] >= 0 else '',
                           received_refer=bool(s['locked'][i]), received_E=round(float(s['E'][i]), 4),
                           backbone_refer=bool(ft[i]), backbone_score=round(float(fts[i]), 4),
                           cell_size=len(idx), median_score=round(float(np.median(sc[idx])), 4))
                if name == 'NMC':
                    row['patient'] = str(s['pats'][i])
                    if inv is None:
                        inv = {v: k_ for k_, v in serials()[0].items()}
                    idmap.append(dict(image=iid, original_file=inv[iid], file=fn))
                if name == 'RLDR':
                    base = Image.open(os.path.join(EX, 'examples', fn)).convert('RGB')
                    ov, present = rl_overlay(iid, base)
                    ov.save(os.path.join(EX, 'examples', fn.replace('.png', '_overlay.png')))
                    row['overlay_lesions'] = ';'.join(present)
                (sel if rank <= k else cand).append(row)
    F.NMC.write_csv(os.path.join(EX, 'selected_examples.csv'), sel)
    F.NMC.write_csv(os.path.join(EX, 'selected_examples_candidates.csv'), cand)
    os.makedirs(PRIV, exist_ok=True)
    os.chmod(PRIV, 0o700)
    pm = os.path.join(PRIV, 'examples_export_nmc_id_map.csv')
    F.NMC.write_csv(pm, idmap)
    os.chmod(pm, 0o600)
    # same-patient check (NMC)
    ps = [r['patient'] for r in sel if r['site'] == 'NMC']
    pc = [r['patient'] for r in sel + cand if r['site'] == 'NMC']
    print('NMC selected', len(ps), 'unique patients', len(set(ps)), '| with candidates', len(pc), 'unique', len(set(pc)))
    dup = {p for p in ps if ps.count(p) > 1}
    print('duplicated patients among selected:', dup)
    print('done')


if __name__ == '__main__':
    main()
