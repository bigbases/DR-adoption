"""Per-image outputs (inference only) for backbones and for the DDR pass.

Models (--models, comma list of groups):
  backbones      the 14 GDRNet runs trained in backbones (ViT-B/16, RETFound; LODO x6 + all6), last/
  gdrnet   existing GDRNet ResNet-50: 20260901_GDRNet_ce_resnet50_lodo-{T} x6 and
           20260909_GDRNet_ce_resnet50_all6, last/ (same weights as multisource/pooled outputs)
  single   the 36 single-source ERM models behind all_domains.npz
           (CORAL: last_*.pth, CE: best_*.pth, i.e. the checkpoint all_domains.npz holds)
  or explicit run ids.

Domains (--domains): any of APTOS DEEPDR FGADR IDRID MESSIDOR RLDR DDR.
GDRBench(mode='test') reads {D}_train.txt then {D}_crossval.txt; the npz marks
which is which in `split`.

Preprocessing = each model's own test transform, identical for every domain,
DDR included (DDR images are read from datasets/GDRBench/images/DDR as they are):
  GDRNet runs  : DGDR get_pre_FundusAug tra_test (Resize 256, CenterCrop 224,
                 normalize), batch 16 (as multisource/pooled prep scripts)
  single-source: single_source get_test_transforms (Resize (224,224), normalize), batch 64
                 (as single_source extract_all)
Normalization: ImageNet mean/std for resnet50 and vit, 0.5/0.5 for retfound (single_source).

Output: $DR_OUT/results/backbones/outputs/<run_id>/<DOMAIN>.npz with
  images (absolute path), labels, split, feats, logits, probs, expected,
  head ('ce'|'coral'), checkpoint, and the head weights (CE: W, b; CORAL: w, biases).
  probs: CE softmax; CORAL p_j from cumulative sigmoid differences (as recal_benchmark).
  expected = sum_j j * p_j.
No metric is computed on DDR. For GDRNet runs on the six GDRBench domains the
script checks argmax against the epoch-100 confusion matrices in the run's
log.txt (LODO: target 'test'; all6: pooled crossval 'val'), and for single-source
models it checks the IDRID slice against all_domains.npz, only when those
domains are part of the call.

  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python training/infer_outputs.py \
      --models backbones --domains APTOS DEEPDR FGADR IDRID MESSIDOR RLDR
  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python training/infer_outputs.py \
      --models backbones,gdrnet,single --domains DDR
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import backbone_patch  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from torchvision import transforms  # noqa: E402

PROJ = backbone_patch.PROJ
DATA_ROOT = os.path.join(PROJ, 'datasets', 'GDRBench')
RUNS = DR_OUT + '/runs'
OUT = os.environ.get('BACKBONES_OUT', DR_OUT + '/results/backbones/outputs')  # override only for tests
SIX = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR']
BACKBONES_DATE = '20260930'
K = 5


def backbones_runs():
    return ([f'{BACKBONES_DATE}_GDRNet_ce_{bb}_lodo-{t}' for bb in ('vit', 'retfound') for t in SIX]
            + [f'{BACKBONES_DATE}_GDRNet_ce_{bb}_all6' for bb in ('vit', 'retfound')])


def model_groups(spec):
    ids = []
    for g in spec.split(','):
        if g == 'backbones':
            ids += backbones_runs()
        elif g == 'gdrnet':
            ids += [f'20260901_GDRNet_ce_resnet50_lodo-{t}' for t in SIX] + ['20260909_GDRNet_ce_resnet50_all6']
        elif g == 'single':
            ids += [f'20260821_ERM_coral_{bb}_single-{s}' for bb in ('resnet50', 'vit', 'retfound') for s in SIX]
            ids += [f'20260911_ERM_ce_{bb}_single-{s}' for bb in ('resnet50', 'vit', 'retfound') for s in SIX]
        else:
            ids.append(g)
    return ids


def parse_run(run_id):
    m = re.match(r'\d{8}_(GDRNet|ERM)_(ce|coral)_(resnet50|vit|retfound)_(lodo-\w+|all6|single-\w+)$', run_id)
    assert m, run_id
    algo, head, bb, setting = m.groups()
    return algo, head, bb, setting


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- model loading
class CoralHead(nn.Module):
    """single_source CoralHead, same parameter names."""

    def __init__(self, d):
        super().__init__()
        self.fc = nn.Linear(d, 1, bias=False)
        self.biases = nn.Parameter(torch.zeros(K - 1))

    def forward(self, x):
        return self.fc(x) + self.biases


def load_gdrnet(run_id, bb):
    """DGDR network + Linear classifier from <run>/last/."""
    backbone_patch.apply(bb)
    from configs.defaults import _C as cfg_default
    import modeling.model_manager as models
    from dataset.data_manager import get_pre_FundusAug
    cfg = cfg_default.clone()
    cfg.merge_from_file(os.path.join(backbone_patch.DGDR, 'configs', 'datasets', 'GDRBench.yaml'))
    cfg.ALGORITHM, cfg.BACKBONE = 'GDRNet', bb
    cfg.DATASET.NUM_CLASSES = K
    net = models.get_net(cfg)
    clf = models.get_classifier(net.out_features(), cfg)
    d = os.path.join(RUNS, run_id, 'last')
    paths = [os.path.join(d, 'best_model.pth'), os.path.join(d, 'best_classifier.pth')]
    net.load_state_dict(torch.load(paths[0], map_location='cpu'))
    clf.load_state_dict(torch.load(paths[1], map_location='cpu'))
    _, tra_test, _ = get_pre_FundusAug(cfg)
    heads = {'W': clf.weight.detach().numpy().copy(), 'b': clf.bias.detach().numpy().copy()}
    return net, clf, tra_test, 16, 'last', paths, heads


def load_single(run_id, bb, head):
    """single_source single-source backbone + head; CORAL last, CE best."""
    import timm
    from modeling.resnet import resnet50
    if bb == 'resnet50':
        net = resnet50(pretrained=False)
        d = net.out_features()
    else:
        net = timm.create_model(backbone_patch.TIMM_NAME[bb], pretrained=False, num_classes=0)
        d = net.num_features
    ck = 'last' if head == 'coral' else 'best'
    paths = [os.path.join(RUNS, run_id, f'{ck}_backbone.pth'), os.path.join(RUNS, run_id, f'{ck}_head.pth')]
    net.load_state_dict(torch.load(paths[0], map_location='cpu'))
    h = CoralHead(d) if head == 'coral' else nn.Linear(d, K)
    h.load_state_dict(torch.load(paths[1], map_location='cpu'))
    mean, std = backbone_patch.NORM[bb]
    tra_test = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                   transforms.Normalize(mean=mean, std=std)])
    if head == 'coral':
        heads = {'w': h.fc.weight.detach().numpy().copy(), 'biases': h.biases.detach().numpy().copy()}
    else:
        heads = {'W': h.weight.detach().numpy().copy(), 'b': h.bias.detach().numpy().copy()}
    return net, h, tra_test, 64, ck, paths, heads


def probs_expected(logits, head):
    z = logits.astype(np.float64)
    if head == 'ce':
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        p = e / e.sum(1, keepdims=True)
    else:
        c = 1 / (1 + np.exp(-z))
        p = np.empty((len(c), K))
        p[:, 0] = 1 - c[:, 0]
        p[:, 1:K - 1] = c[:, :-1] - c[:, 1:]
        p[:, K - 1] = c[:, -1]
    return p.astype(np.float32), (p * np.arange(K)).sum(1).astype(np.float32)


def predict_grade(logits, head):
    return logits.argmax(1) if head == 'ce' else (logits > 0).sum(1)


# ---------------------------------------------------------------- checks
def log_confusion(run_id, kind):
    """epoch-100 confusion matrix of 'test' or 'val' from log.txt."""
    lines = open(os.path.join(RUNS, run_id, 'log.txt')).read().splitlines()
    start = next(i for i, l in enumerate(lines) if f'{kind} - epoch: 100,' in l)
    j = next(i for i in range(start, len(lines)) if f'{kind} - confusion matrix' in lines[i])
    rows = []
    for l in lines[j + 1:j + 1 + K]:
        rows.append([int(x) for x in re.findall(r'\d+', l)])
    return np.array(rows)


def cm(y, p):
    c = np.zeros((K, K), int)
    np.add.at(c, (y, p), 1)
    return c


# ---------------------------------------------------------------- main
def run_model(run_id, domains, args):
    from dataset.GDRBench import GDRBench
    algo, head, bb, setting = parse_run(run_id)
    if algo == 'GDRNet':
        net, clf, tra, bs, ck, wpaths, heads = load_gdrnet(run_id, bb)
    else:
        net, clf, tra, bs, ck, wpaths, heads = load_single(run_id, bb, head)
    net, clf = net.cuda().eval(), clf.cuda().eval()
    out_dir = os.path.join(OUT, run_id)
    os.makedirs(out_dir, exist_ok=True)
    rec = {'run_id': run_id, 'algo': algo, 'head': head, 'backbone': bb, 'setting': setting,
           'checkpoint': ck, 'batch': bs, 'transform': str(tra),
           'weights': {p: sha256(p) for p in wpaths}, 'domains': {}, 'checks': {}}
    preds = {}
    for D in domains:
        ds = GDRBench(root=DATA_ROOT, source_domains=[], target_domains=[D], mode='test', trans_basic=tra)
        n_tr = sum(1 for l in open(os.path.join(DATA_ROOT, 'splits', f'{D}_train.txt')) if l.strip())
        loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4)
        feats, logits = [], []
        with torch.no_grad():
            for image, label, domain, _ in loader:
                f = net(image.cuda())
                feats.append(f.cpu().numpy().astype(np.float32))
                logits.append(clf(f).cpu().numpy().astype(np.float32))
        feats, logits = np.concatenate(feats), np.concatenate(logits)
        labels = np.asarray(ds.label, dtype=np.int64)
        images = np.array([os.path.abspath(p) for p in ds.data])
        assert len(images) == len(logits) == len(labels)
        split = np.array(['train'] * n_tr + ['crossval'] * (len(images) - n_tr))
        p, e = probs_expected(logits, head)
        path = os.path.join(out_dir, f'{D}.npz')
        np.savez_compressed(path, images=images, labels=labels, split=split, feats=feats,
                            logits=logits, probs=p, expected=e, head=np.array(head),
                            checkpoint=np.array(ck), **heads)
        rec['domains'][D] = {'n': int(len(images)), 'n_train': int(n_tr),
                             'n_crossval': int(len(images) - n_tr), 'path': path}
        preds[D] = (labels, predict_grade(logits, head), split, logits)
        print(f'{run_id} {D}: n={len(images)} -> {path}', flush=True)

    # checks (never on DDR)
    if algo == 'GDRNet':
        if setting.startswith('lodo-'):
            T = setting[5:]
            if T in preds:
                y, pr, _, _ = preds[T]
                ok = bool((cm(y, pr) == log_confusion(run_id, 'test')).all())
                rec['checks']['target_cm_equals_log_epoch100'] = ok
        elif all(d in preds for d in SIX):
            c = sum(cm(preds[d][0][preds[d][2] == 'crossval'], preds[d][1][preds[d][2] == 'crossval']) for d in SIX)
            rec['checks']['pooled_crossval_cm_equals_log_epoch100'] = bool((c == log_confusion(run_id, 'val')).all())
    elif 'IDRID' in preds:
        ref = np.load(os.path.join(RUNS, run_id, 'all_domains.npz'))
        sl = ref['domains'] == SIX.index('IDRID')
        rec['checks']['idrid_max_abs_logit_diff_vs_all_domains'] = float(
            np.abs(ref['logits'][sl] - preds['IDRID'][3]).max())
        rec['checks']['idrid_labels_equal'] = bool((ref['labels'][sl] == preds['IDRID'][0]).all())
    print(run_id, 'checks', rec['checks'], flush=True)
    del net, clf
    torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', required=True)
    ap.add_argument('--domains', nargs='+', required=True)
    ap.add_argument('--tag', default=None, help='manifest name suffix')
    args = ap.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES', '') != '', 'set CUDA_VISIBLE_DEVICES to one GPU'
    for D in args.domains:
        assert D in SIX + ['DDR'], D
    ids = model_groups(args.models)
    t0 = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    recs = []
    for rid in ids:
        try:
            recs.append(run_model(rid, args.domains, args))
        except Exception as e:  # e.g. a run that failed to train; keep going, record it
            print(f'FAILED {rid}: {e!r}', flush=True)
            recs.append({'run_id': rid, 'error': repr(e)})
            torch.cuda.empty_cache()
    os.makedirs(OUT, exist_ok=True)
    tag = args.tag or ('_'.join(args.domains) if len(args.domains) < 3 else 'six')
    man = os.path.join(OUT, f'manifest_{tag}_{time.strftime("%Y%m%d_%H%M%S")}.json')
    with open(man, 'w') as f:
        json.dump({'script': os.path.relpath(__file__, REPO), 'script_sha256': sha256(__file__),
                   'patch_sha256': sha256(backbone_patch.__file__),
                   'gpu': 'CUDA_VISIBLE_DEVICES=' + os.environ.get('CUDA_VISIBLE_DEVICES', ''), 'start': t0,
                   'finish': time.strftime('%Y-%m-%d %H:%M:%S %Z'),
                   'models': args.models, 'domains': args.domains, 'runs': recs}, f, indent=1)
    print('manifest', man)


if __name__ == '__main__':
    main()
