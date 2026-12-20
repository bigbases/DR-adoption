"""ReachCheck: the adoption decision procedure for a DR grading model received from elsewhere (Steps 1 and 2 of the paper).

Input: a CSV file with one row per labelled image of the receiving site.
  image_id     any identifier of the image
  grade        the site's reference grade on the international scale, 0-4 (referable = grade >= 2);
               a column `referable` (0/1) may be given instead
  p0 ... p4    the received model's grade probabilities (softmax output, rows sum to 1)
  patient_id   optional; if present, the bootstrap resamples patients instead of images
  profile      optional; the lesion profile of the image (e.g. "exudates only, no MA"), used by Step 2

Output (in --out): report.md (readable report), step1.json, step2.csv (if `profile` is given).

  python procedure/adoption_check.py --input site.csv --out report/ [--n-boot 2000] [--seed 20261130]

Definitions are those of the paper: target = referral sensitivity > 0.85 and specificity > 0.825; locked decision
rule = refer if the grade of maximum probability is >= 2; scores s = expected grade and P = P(y >= 2 | x);
Spec85(u) = highest specificity of a threshold on u (refer if u >= t) that keeps sensitivity >= 0.85.
"""
import argparse
import csv
import json
import os

import numpy as np

TARGET_SENS, TARGET_SPEC = 0.85, 0.825
MIN_PROFILE = 20


# ------------------------------------------------------------------ statistics (as analysis/step1_diagnosis.py)
def spec85(score, pos, W):
    """Max specificity among thresholds with sensitivity >= 0.85 (refer if score >= t). W (R, n) integer weights.
    -> (R,) float (nan if a class has zero weight). Identical to analysis/step1_diagnosis.spec85."""
    W = np.asarray(W, np.int64)
    ps = score[pos]
    o = np.argsort(-ps, kind='mergesort')
    cw = np.cumsum(W[:, pos][:, o], 1)
    tot = cw[:, -1] if cw.shape[1] else np.zeros(W.shape[0], np.int64)
    k = (cw * 100 >= 85 * tot[:, None]).argmax(1) if cw.shape[1] else np.zeros(W.shape[0], int)
    t = ps[o][k] if len(ps) else np.full(W.shape[0], np.nan)
    ns = score[~pos]
    o2 = np.argsort(ns, kind='mergesort')
    cn = np.cumsum(W[:, ~pos][:, o2], 1)
    totn = cn[:, -1] if cn.shape[1] else np.zeros(W.shape[0], np.int64)
    idx = np.searchsorted(ns[o2], t, side='left')
    below = np.where(idx > 0, cn[np.arange(W.shape[0]), np.maximum(idx - 1, 0)], 0) if cn.shape[1] else 0
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where((tot > 0) & (totn > 0), below / totn, np.nan)


def sens_spec(refer, pos, W):
    """Weighted sensitivity and specificity of a fixed decision, per row of W."""
    W = np.asarray(W, np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        sens = (W * (refer & pos)).sum(1) / (W * pos).sum(1)
        spec = (W * (~refer & ~pos)).sum(1) / (W * ~pos).sum(1)
    return sens, spec


def specmatched_refer(score, pos, W):
    """(R, n) bool: refer if score > the weighted 0.825-quantile of negative scores (per row of W).
    Identical to analysis/rq1_lastlayer_pilot.specmatched_refer (the lesion-profile audit)."""
    ns = score[~pos]
    o = np.argsort(ns, kind='mergesort')
    cw = np.cumsum(np.asarray(W, np.float64)[:, ~pos][:, o], 1)
    k = (cw >= 0.825 * cw[:, -1:] - 1e-9).argmax(1)
    q = ns[o][k]
    return score[None, :] > q[:, None]


def boot_weights(n, groups, n_boot, rng):
    """(n_boot + 1, n) integer weights. Row 0 = all ones (point estimate). Rows 1.. = bootstrap counts of images, or of
    patients when `groups` (patient index per image) is given; an image gets its patient's count."""
    W = np.ones((n_boot + 1, n), np.int64)
    if groups is None:
        for b in range(n_boot):
            W[b + 1] = np.bincount(rng.integers(0, n, n), minlength=n)
    else:
        npat = groups.max() + 1
        for b in range(n_boot):
            W[b + 1] = np.bincount(rng.integers(0, npat, npat), minlength=npat)[groups]
    return W


def estimate(reps):
    """Point estimate (row 0) and 95% percentile interval (rows 1..)."""
    r = reps[1:][np.isfinite(reps[1:])]
    lo, hi = (float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))) if len(r) else (np.nan, np.nan)
    return dict(estimate=float(reps[0]), lo=lo, hi=hi)


def contains(e, v):
    return e['lo'] <= v <= e['hi']


def category(sens, spec, s85):
    if not np.isfinite(s85):
        return 'not estimable'
    if sens > TARGET_SENS and spec > TARGET_SPEC:
        return 'target met'
    return 'threshold problem' if s85 >= TARGET_SPEC else 'ordering problem'


ACTIONS = {
    'target met': 'Use the model unchanged. Monitor it by repeating Step 1 on newly graded images, and diagnose again '
                  'after a change of camera, population or grading protocol.',
    'threshold problem': 'Recalibrate both the grades and the referral decision. Re-fit the grading thresholds by the '
                         'midpoint rule and reset the referral threshold on P(y>=2|x) (only when Spec85 on P(y>=2|x) '
                         'is >= 0.825), preferably with a margin (lower-bound rule or 0.90 rule). Check the resulting '
                         'operating point on local images not used for adjustment. A threshold problem does not '
                         'guarantee success with few labels.',
    'ordering problem': 'Stop recalibrating. Consider, in order, reviewing the reference standard (Step 2 points to the '
                        'images to re-examine), retraining the model on local images and turning to another model. If '
                        'affordable retraining fails, defer adoption and diagnose again when a new model or a revised '
                        'reference standard becomes available.',
}


# ------------------------------------------------------------------ the procedure
def step1(pos, probs, W):
    s = probs @ np.arange(probs.shape[1])
    p2 = probs[:, 2:].sum(1)
    locked = probs.argmax(1) >= 2
    sens, spec = sens_spec(locked, pos, W)
    out = dict(locked_sensitivity=estimate(sens), locked_specificity=estimate(spec),
               spec85_s=estimate(spec85(s, pos, W)), spec85_P=estimate(spec85(p2, pos, W)))
    ls, lp = out['locked_sensitivity'], out['locked_specificity']
    cat = category(ls['estimate'], lp['estimate'], out['spec85_s']['estimate'])
    cat_p = category(ls['estimate'], lp['estimate'], out['spec85_P']['estimate'])
    flags = []
    if contains(out['spec85_s'], TARGET_SPEC):
        flags.append('borderline: the Spec85 interval contains 0.825')
    if cat_p != cat:
        flags.append(f'borderline: the diagnosis on P(y>=2|x) is "{cat_p}"')
    missed = [(k, t) for k, t in (('locked_sensitivity', TARGET_SENS), ('locked_specificity', TARGET_SPEC))
              if not out[k]['estimate'] > t]
    if cat == 'target met':
        ta = contains(ls, TARGET_SENS) or contains(lp, TARGET_SPEC)
    else:
        ta = all(contains(out[k], t) for k, t in missed)
    if ta:
        flags.append('borderline target attainment: whether the locked rule meets the target could change')
    stop = out['spec85_s']['estimate'] < TARGET_SPEC and out['spec85_P']['estimate'] < TARGET_SPEC
    action = ACTIONS.get(cat, '')
    if cat == 'ordering problem' and not stop:
        action = ('Spec85 on P(y>=2|x) is >= 0.825, so recalibration is not stopped. ' + action)
    if any(f.startswith('borderline:') for f in flags):
        action += (' The diagnosis is borderline: enlarge the evaluation set before choosing a branch; if that is not '
                   'possible, referral-threshold resetting may be tried when Spec85 on P(y>=2|x) is >= 0.825.')
    out.update(diagnosis=cat, diagnosis_on_P=cat_p, flags=flags, stop_recalibration=bool(stop), action=action)
    return out, s


def step2(s, pos, profiles, W, min_n=MIN_PROFILE):
    """Referral rate per lesion profile at a common specificity of 0.825 (threshold on s)."""
    refer = specmatched_refer(s, pos, W)
    Wf = np.asarray(W, np.float64)
    rows = []
    for prof in sorted(set(profiles)):
        for lab, cls in (('referable', pos), ('non-referable', ~pos)):
            m = (profiles == prof) & cls
            n = int(m.sum())
            if n == 0:
                continue
            with np.errstate(invalid='ignore', divide='ignore'):
                rate = (Wf[:, m] * refer[:, m]).sum(1) / Wf[:, m].sum(1)
            e = estimate(rate)
            rows.append(dict(profile=prof, images=lab, n=n, reported=n >= min_n, referral_rate=e['estimate'],
                             lo=e['lo'], hi=e['hi']))
    return rows


# ------------------------------------------------------------------ input / output
def read_input(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit('empty input')
    cols = rows[0].keys()
    pcols = sorted([c for c in cols if c[:1] == 'p' and c[1:].isdigit()], key=lambda c: int(c[1:]))
    if [int(c[1:]) for c in pcols] != list(range(len(pcols))) or len(pcols) < 3:
        raise SystemExit('need probability columns p0, p1, ... (at least p0-p2)')
    probs = np.array([[float(r[c]) for c in pcols] for r in rows])
    if not np.allclose(probs.sum(1), 1, atol=1e-3):
        raise SystemExit('probabilities do not sum to 1 in every row')
    if 'grade' in cols:
        pos = np.array([int(float(r['grade'])) >= 2 for r in rows])
    elif 'referable' in cols:
        pos = np.array([int(float(r['referable'])) == 1 for r in rows])
    else:
        raise SystemExit('need a column `grade` (0-4) or `referable` (0/1)')
    groups = None
    if 'patient_id' in cols and all(r['patient_id'] for r in rows):
        _, groups = np.unique([r['patient_id'] for r in rows], return_inverse=True)
    profiles = np.array([r['profile'] for r in rows]) if 'profile' in cols else None
    return dict(pos=pos, probs=probs, groups=groups, profiles=profiles, n=len(rows))


def fmt(e):
    return f"{e['estimate']:.3f} [{e['lo']:.3f}, {e['hi']:.3f}]"


def write_report(out_dir, d, r1, r2, args):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'step1.json'), 'w') as f:
        json.dump(dict(n_images=d['n'], n_referable=int(d['pos'].sum()),
                       n_patients=None if d['groups'] is None else int(d['groups'].max() + 1),
                       n_boot=args.n_boot, seed=args.seed, **r1), f, indent=2)
    L = ['# ReachCheck report', '',
         f"Images: {d['n']} ({int(d['pos'].sum())} referable, {int((~d['pos']).sum())} non-referable)"
         + ('' if d['groups'] is None else f"; patients: {int(d['groups'].max() + 1)} (bootstrap by patient)")
         + f". Intervals: 95% percentile, {args.n_boot} bootstrap replicates, seed {args.seed}.", '',
         '## Step 1: diagnosis', '',
         '| Quantity | Estimate [95% interval] |', '|---|---|',
         f"| Locked rule sensitivity (target > 0.85) | {fmt(r1['locked_sensitivity'])} |",
         f"| Locked rule specificity (target > 0.825) | {fmt(r1['locked_specificity'])} |",
         f"| Spec85 on s (expected grade) | {fmt(r1['spec85_s'])} |",
         f"| Spec85 on P(y>=2\\|x) | {fmt(r1['spec85_P'])} |", '',
         f"Diagnosis: **{r1['diagnosis']}**.", '']
    L += [f'- {x}' for x in r1['flags']] + ([''] if r1['flags'] else [])
    L += [f"Indicated action: {r1['action']}", '']
    if r2 is not None:
        L += ['## Step 2: lesion-profile audit', '',
              f'Referral rate at a common specificity of 0.825 (threshold on s). Profiles with fewer than '
              f'{args.min_profile} images are listed in step2.csv but not here.', '',
              '| Profile | Images | n | Referral rate [95% interval] |', '|---|---|---|---|']
        for r in r2:
            if r['reported']:
                L.append(f"| {r['profile']} | {r['images']} | {r['n']} | {r['referral_rate']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] |")
        L += ['', 'A referable profile referred less often than the others, or a non-referable profile referred more '
                  'often, marks disagreement between the model and the reference standard. The audit does not tell '
                  'its cause.', '']
        with open(os.path.join(out_dir, 'step2.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(r2[0].keys()))
            w.writeheader()
            w.writerows(r2)
    with open(os.path.join(out_dir, 'report.md'), 'w') as f:
        f.write('\n'.join(L))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=20261130)
    ap.add_argument('--min-profile', type=int, default=MIN_PROFILE)
    args = ap.parse_args(argv)
    d = read_input(args.input)
    W = boot_weights(d['n'], d['groups'], args.n_boot, np.random.default_rng(args.seed))
    r1, s = step1(d['pos'], d['probs'], W)
    r2 = step2(s, d['pos'], d['profiles'], W, args.min_profile) if d['profiles'] is not None else None
    write_report(args.out, d, r1, r2, args)
    print(f"diagnosis: {r1['diagnosis']}" + (f" ({'; '.join(r1['flags'])})" if r1['flags'] else '')
          + f" -> {os.path.join(args.out, 'report.md')}")


if __name__ == '__main__':
    main()
