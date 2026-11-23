"""E25 step 2 (one GPU): backbone fine-tuning of the received GDRNet ResNet-50 (last checkpoint) with a new
binary referral head, per run of runs.csv. Settings are fixed by the pre-registration (no tuning runs).

  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python experiments/E25_finetune/e25_train.py run
  CUDA_VISIBLE_DEVICES=0 python experiments/E25_finetune/e25_train.py synthetic --out <scratch> [--epochs 2]
      (random labels on real images, code/timing check only; results discarded)

Per run: train on the N-sample minus validation (20%), BCE with class weights (x3 for selected lesion profiles in the
'check' condition), AdamW (backbone 1e-4, head 1e-3, wd 1e-4), batch 16, <= 30 epochs, early stopping on validation
referral AUC (patience 5), best epoch kept; T0 threshold on validation; scores on the evaluation side saved.
A finished run (scores file present) is never rerun.
"""
import os as _os  # release: path settings (see README, Paths)
PROJ_ROOT = _os.environ.get('DR_PROJ', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
import argparse
import copy
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJ, 'experiments', 'E14_backbone_ext'))
import infer_outputs as IO  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torchvision import transforms  # noqa: E402

OUT = DR_OUT + '/analyses/E25'
RUNS = DR_OUT + '/runs'
PREREG = os.path.join(OUT, 'README_prereg_frozen.md')
PREREG_SHA = 'eb55c73a0f547fc2f819a1dc87fba454ae20b103901c690a3abd738de88fab81'
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TRAIN_T = transforms.Compose([transforms.Resize(256), transforms.RandomCrop(224), transforms.RandomHorizontalFlip(),
                              transforms.RandomVerticalFlip(), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
EVAL_T = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
MAX_EP, PATIENCE, BS = 30, 5, 16


class DS(Dataset):
    def __init__(self, paths, labels, weights, tra):
        self.p, self.y, self.w, self.t = paths, labels, weights, tra

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return self.t(Image.open(self.p[i]).convert('RGB')), np.float32(self.y[i]), np.float32(self.w[i])


class Net(nn.Module):
    def __init__(self, backbone, d):
        super().__init__()
        self.backbone, self.head = backbone, nn.Linear(d, 1)

    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(1)


def scores(model, paths, workers=6):
    dl = DataLoader(DS(paths, np.zeros(len(paths)), np.ones(len(paths)), EVAL_T), batch_size=64, shuffle=False,
                    num_workers=workers)
    model.eval()
    out = []
    with torch.no_grad():
        for x, _, _ in dl:
            out.append(torch.sigmoid(model(x.cuda())).cpu().numpy())
    return np.concatenate(out)


def t0_threshold(s, pos):
    v = np.sort(s[pos])[::-1]
    return float(v[-(-85 * len(v) // 100) - 1])


def train_one(run_row, unit, out_dir, ckpt_dir, max_ep=MAX_EP):
    seed = int(run_row['torch_seed'])
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    net, _clf, _t, _bs, _ck, wpaths, _h = IO.load_gdrnet(run_row['model'], 'resnet50')
    model = Net(net, net.out_features()).cuda()
    tr, val = unit['train_idx'][~unit['val']], unit['train_idx'][unit['val']]
    y = unit['ref'].astype(int)
    ytr = y[tr]
    w = np.where(ytr == 1, len(ytr) / (2 * ytr.sum()), len(ytr) / (2 * (len(ytr) - ytr.sum())))
    if run_row['condition'] == 'check':
        w = w * np.where(np.isin(unit['cat'][tr], unit['selected']), 3.0, 1.0)
    g = torch.Generator()
    g.manual_seed(seed)
    dl = DataLoader(DS(unit['paths'][tr], ytr, w, TRAIN_T), batch_size=BS, shuffle=True, num_workers=6,
                    generator=g, worker_init_fn=lambda k: np.random.seed((seed + k) % (2 ** 32)), drop_last=False)
    opt = torch.optim.AdamW([{'params': model.backbone.parameters(), 'lr': 1e-4},
                             {'params': model.head.parameters(), 'lr': 1e-3}], weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss(reduction='none')
    hist, best, best_state, bad = [], -1.0, None, 0
    t0 = time.time()
    for ep in range(1, max_ep + 1):
        model.train()
        tot = 0.0
        for x, yy, ww in dl:
            x, yy, ww = x.cuda(), yy.cuda(), ww.cuda()
            loss = (lossf(model(x), yy) * ww).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(x)
        sv = scores(model, unit['paths'][val])
        auc = float(roc_auc_score(y[val], sv))
        hist.append(dict(epoch=ep, train_loss=tot / len(tr), val_auc=auc, seconds=round(time.time() - t0, 1)))
        if auc > best + 1e-12:
            best, bad = auc, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            best_ep = ep
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    sv = scores(model, unit['paths'][val])
    thr = t0_threshold(sv, y[val] == 1)
    se = scores(model, unit['paths'][unit['eval_idx']])
    name = f"{run_row['key']}__{run_row['condition']}"
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(best_state, os.path.join(ckpt_dir, name + '.pt'))
    np.savez_compressed(os.path.join(out_dir, 'scores', name + '.npz'), eval_idx=unit['eval_idx'], score=se,
                        threshold=thr, val_score=sv, val_idx=val, best_epoch=best_ep, best_val_auc=best)
    with open(os.path.join(out_dir, 'train_log', name + '.json'), 'w') as f:
        json.dump(dict(run=run_row, history=hist, best_epoch=best_ep, stopped_epoch=hist[-1]['epoch'],
                       best_val_auc=best, threshold=thr, weights_sha256={p: IO.sha256(p) for p in wpaths},
                       seconds=round(time.time() - t0, 1)), f, indent=1)
    return hist[-1]['epoch'], best_ep, round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'synthetic'])
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--epochs', type=int, default=2)
    a = ap.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES', '') != '', 'set CUDA_VISIBLE_DEVICES to one GPU'
    for d in ('scores', 'train_log'):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    if a.stage == 'synthetic':
        assert not a.out.startswith(OUT)
        import glob
        rng = np.random.default_rng(0)
        paths = np.array(sorted(glob.glob(DR_OUT + '/NMC_prep512/*.png'))[:3000])
        idx = rng.choice(len(paths), 795 + 1100, replace=False)
        unit = dict(train_idx=idx[:795], val=np.arange(795) < 159, eval_idx=idx[795:], paths=paths,
                    ref=rng.integers(0, 2, len(paths)).astype(np.int8), cat=np.full(len(paths), -1), selected=np.array([], int))
        row = dict(key='SYN', model='20260901_GDRNet_ce_resnet50_lodo-RLDR', condition='random', torch_seed=1)
        print('synthetic', train_one(row, unit, a.out, None, max_ep=a.epochs))
        return
    assert PREREG_SHA and IO.sha256(PREREG) == PREREG_SHA, 'pre-registration changed or missing'
    rows = list(csv.DictReader(open(os.path.join(OUT, 'runs.csv'))))
    log = open(os.path.join(OUT, 'train_log', 'progress.txt'), 'a')
    for i, r in enumerate(rows):
        name = f"{r['key']}__{r['condition']}"
        if os.path.exists(os.path.join(OUT, 'scores', name + '.npz')):
            continue
        unit = dict(np.load(os.path.join(OUT, 'units', r['key'] + '.npz'), allow_pickle=False))
        stop, best, sec = train_one(r, unit, OUT, os.path.join(RUNS, 'E25_finetune'))
        print(f'{time.strftime("%F %T")} [{i + 1}/{len(rows)}] {name} stopped {stop} best {best} {sec}s', file=log, flush=True)
    print('done', file=log, flush=True)


if __name__ == '__main__':
    main()
