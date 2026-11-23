"""E25 step 1 (CPU, no performance): define the fine-tuning runs — training N-sample (E24 first N draw), 80/20
train/validation split (same units: image / E16 duplicate group / patient), check-based profile selection from the
locked model on the training side only, and the evaluation side. Writes OUT/units/<run_key>.npz and runs.csv.

  python experiments/E25_finetune/e25_units.py [--out DIR]
"""
import os as _os  # release: path settings (see README, Paths)
PROJ_ROOT = _os.environ.get('DR_PROJ', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
for d in ('E18_final', 'E21_nmc', 'E22_diag', 'E23_lastlayer', 'E24_lastlayer_all'):
    sys.path.insert(0, os.path.join(PROJ, 'experiments', d))
import e18_common as C18  # noqa: E402
import e21_common as C21  # noqa: E402
import s2_analysis as S2A  # noqa: E402
import lastlayer as L23  # noqa: E402
import lastlayer_all as L24  # noqa: E402

OUT = DR_OUT + '/analyses/E25'
PER_IMAGE = DR_OUT + '/analyses/E19/task1/per_image'
GDR_IMG = os.path.join(PROJ, 'datasets', 'GDRBench', 'images')
SEED = 20261015
SIX = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR']
TCODE = {'RLDR': 0, 'DDR': 1, 'NMC': 2, 'APTOS': 3}


def lodo(t):
    return f'20260901_GDRNet_ce_resnet50_lodo-{t}'


ALL6 = '20260909_GDRNet_ce_resnet50_all6'


def run_plan():
    """(model run, setting, target, unit list, conditions)"""
    plan = [(lodo('RLDR'), 'S2', 'RLDR', range(5), ('random', 'check')),
            (lodo('APTOS'), 'S2', 'APTOS', range(5), ('random',))]
    for t in SIX:
        plan.append((lodo(t), 'S2', 'DDR', range(5), ('random',)))
        plan.append((lodo(t), 'S2', 'NMC', range(5), ('random', 'check')))
    plan += [(ALL6, 'S3', 'NMC', range(5), ('random', 'check')), (ALL6, 'S3', 'DDR', range(5), ('random',))]
    return plan


def per_image_job(run, target):
    src = run.split('_')[-1]
    s = 'S3' if src == 'all6' else 'S2'
    return os.path.join(PER_IMAGE, f'{s}__resnet50__ce__{src}__{target}.npz')


def val_split(groups, strat, rng):
    """20% validation by whole groups, stratified by the group's maximum label; >= 20% of each stratum's images."""
    gmax, gimg = {}, {}
    for g, s in zip(groups, strat):
        gmax[g] = max(gmax.get(g, -1), s)
        gimg[g] = gimg.get(g, 0) + 1
    val = set()
    for s in sorted(set(gmax.values())):
        members = sorted(g for g in gmax if gmax[g] == s)
        target = 0.2 * sum(gimg[g] for g in members)
        cur = 0
        for j in rng.permutation(len(members)):
            if cur >= target:
                break
            val.add(members[j])
            cur += gimg[members[j]]
    return np.array([g in val for g in groups])


def select_profiles(cat, pos, refer0):
    """Check-based selection on the training side: referral-positive images by lesion combination; combinations with
    >= 20 images, lowest locked referral rate first, until the selected images reach >= 20% of the positives."""
    rows = []
    for c in range(len(S2A.CATS)):
        m = pos & (cat == c)
        if m.sum() >= 20:
            rows.append((refer0[m].mean(), c, int(m.sum())))
    rows.sort()
    sel, cum, tot = [], 0, int(pos.sum())
    for rate, c, n in rows:
        if cum >= 0.2 * tot:
            break
        sel.append(c)
        cum += n
    return sel, [dict(category=S2A.CATS[c], locked_refer_rate=round(float(r), 4), n=n, selected=c in sel)
                 for r, c, n in rows]


def build(out):
    os.makedirs(os.path.join(out, 'units'), exist_ok=True)
    data = S2A.load_data()
    S2A.G['data'] = data
    sd = S2A.build_set('main', data)
    nmc_paths = np.array([C21.prep_path(i) for i in data['image_id'][sd['idx']]])
    half = {u['split']: u for u in sd['units']['half']}
    runs, sel_rows = [], []
    for run, setting, target, units, conds in run_plan():
        for u in units:
            if target == 'NMC':
                cal, npat = L24.n_draw_nmc(sd['y'], sd['pats'], half[u]['cal'], np.random.default_rng([20261014, 2, u, 0]))
                ev = np.nonzero(half[u]['ev'])[0]
                y = sd['y']
                pos = y >= 2
                groups, strat = sd['pats'][cal], y[cal]
                E_all, P2_all, pred0_all = S2A.load_scores(run, data)
                refer0 = (pred0_all[sd['idx']] >= 2)
                cat = sd['cat']
                paths, grade = nmc_paths, y
                vrng = np.random.default_rng([SEED, 2, u])
            else:
                z = np.load(per_image_job(run, target))
                meta = json.loads(str(z['meta']))
                code, di = meta['set_code'], meta['dom_idx']
                y = z['y'].astype(int)
                pos = y >= 2
                rep, dr = (0, u) if target == 'DDR' else (u, 0)
                cal, _ = L24.n_draw_public(y, np.nonzero(z['cal_mask'][rep])[0],
                                           np.random.default_rng([20261014, 1, code, di, rep, dr]))
                ev = np.nonzero(z['eval_mask'][rep])[0]
                gall = L23.ddr_groups(C18.ddr_set('DDR')[0]) if target == 'DDR' else np.arange(len(y))
                groups, strat = gall[cal], y[cal]
                refer0 = locked_grade(z['probs_pre'], meta['head']) >= 2   # pred_M0 holds eval images only (-1 elsewhere)
                cat = L24.lesion_cats(target, np.array([str(p) for p in z['images']])) if target == 'RLDR' else None
                paths = np.array([os.path.join(GDR_IMG, str(p)) for p in z['images']])
                grade = y
                vrng = np.random.default_rng([SEED, 1, code, di, rep, dr])
            val = val_split(groups, strat, vrng)
            assert pos[cal][val].any() and (~pos[cal][val]).any() and pos[cal][~val].any()
            sel, prof = ([], [])
            if 'check' in conds:
                sel, prof = select_profiles(cat[cal], pos[cal], refer0[cal])
                for p in prof:
                    sel_rows.append(dict(model=run, target=target, unit=u, **p))
            key = f'{target}__{run.split("_")[-1]}__u{u}'
            np.savez_compressed(os.path.join(out, 'units', key + '.npz'), train_idx=cal, val=val, eval_idx=ev,
                                paths=paths, grade=grade, ref=pos.astype(np.int8),
                                cat=(cat if cat is not None else np.full(len(paths), -1)),
                                selected=np.array(sel, int), refer0=refer0.astype(np.int8))
            for cond in conds:
                runs.append(dict(key=key, model=run, setting=setting, target=target, unit=u, condition=cond,
                                 n_train=int((~val).sum()), n_val=int(val.sum()), n_eval=len(ev),
                                 selected=';'.join(S2A.CATS[c] for c in sel) if cond == 'check' else '',
                                 torch_seed=int(np.random.default_rng([SEED, 7, TCODE[target], u,
                                                                       zlib_hash(run)]).integers(2 ** 31))))
    C21.write_csv(os.path.join(out, 'runs.csv'), runs)
    C21.write_csv(os.path.join(out, 'selected_profiles.csv'), sel_rows)
    return runs


def locked_grade(probs, head):
    """Locked (M0) grade for every image from the saved probabilities: CE argmax; CORAL = #{P(y > j) > 0.5}.
    Equals E19 pred_M0 wherever that is defined (checked: 0 mismatches of 4,247,781)."""
    p = probs.astype(np.float64)
    if head == 'ce':
        return p.argmax(1)
    return (1 - np.cumsum(p, 1)[:, :4] > 0.5).sum(1)


def zlib_hash(s):
    import zlib
    return zlib.crc32(s.encode()) % 100000


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    r = build(a.out)
    print(len(r), 'runs')
