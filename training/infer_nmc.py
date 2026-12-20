"""nmc task 4b: per-image outputs of the 57 public_sites models on NMC (inference only, one GPU).

Uses training/infer_outputs.py unchanged (model loaders, each model's own test transform,
batch sizes, probs/expected); only the image list differs: the GDRBench-format NMC images of prep.py, opened
like DGDR's GDRBench test loader (PIL .convert('RGB') -> transform). Every image is inferred, excluded ones too;
the exclusion columns mark them.

Output: $DR_OUT/results/backbones/outputs/<run>/NMC.npz with the backbones keys (images = prepared PNG path,
labels = ICDR front stage 0/1/2 (2 = 2 or more), -1 when not defined, split = 'nmc', feats, logits, probs,
expected, head, checkpoint, head weights) plus image_id, patient_serial, stage, pdr, reason_main/sens1/sens2,
in_main/in_sens1/in_sens2, file_corrupt.

  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python training/infer_nmc.py verify
  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python training/infer_nmc.py run
"""
import os as _os  # paths: see README, section Paths
import sys as _sys
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROJ_ROOT = _os.environ.get('DR_PROJ', REPO)
DR_OUT = _os.environ.get('DR_OUT', _os.path.join(PROJ_ROOT, 'outputs'))
_sys.path[:0] = [p for p in (_os.path.join(REPO, d) for d in ('analysis', 'data_prep', 'training')) if p not in _sys.path]
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import nmc_common as C  # noqa: E402
import infer_outputs as IO  # noqa: E402

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

VERIFY = ['20260901_GDRNet_ce_resnet50_lodo-RLDR', '20260930_GDRNet_ce_retfound_lodo-APTOS',
          '20260821_ERM_coral_vit_single-APTOS']


class Files(Dataset):
    def __init__(self, paths, tra):
        self.paths, self.tra = paths, tra

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tra(Image.open(self.paths[i]).convert('RGB'))


def load(run_id):
    algo, head, bb, setting = IO.parse_run(run_id)
    if algo == 'GDRNet':
        net, clf, tra, bs, ck, wpaths, heads = IO.load_gdrnet(run_id, bb)
    else:
        net, clf, tra, bs, ck, wpaths, heads = IO.load_single(run_id, bb, head)
    return head, net.cuda().eval(), clf.cuda().eval(), tra, bs, ck, wpaths, heads


def infer(net, clf, tra, bs, paths):
    feats, logits = [], []
    with torch.no_grad():
        for x in DataLoader(Files(paths, tra), batch_size=bs, shuffle=False, num_workers=4):
            f = net(x.cuda())
            feats.append(f.cpu().numpy().astype(np.float32))
            logits.append(clf(f).cpu().numpy().astype(np.float32))
    return np.concatenate(feats), np.concatenate(logits)


def gdr_idrid_paths():
    rel = []
    for part in ('train', 'crossval'):
        for line in open(os.path.join(IO.DATA_ROOT, 'splits', f'IDRID_{part}.txt')):
            if line.strip():
                rel.append(os.path.join(IO.DATA_ROOT, 'images', line.split()[0]))
    return rel


def verify():
    res = {}
    paths = gdr_idrid_paths()
    for rid in VERIFY:
        head, net, clf, tra, bs, ck, _, _ = load(rid)
        _, lg = infer(net, clf, tra, bs, paths)
        p = os.path.join(IO.OUT, rid, 'IDRID.npz')
        if os.path.exists(p):
            f = np.load(p)
            assert [os.path.abspath(x) for x in paths] == [str(x) for x in f['images']]
            ref, src = f['logits'], 'backbones outputs IDRID.npz'
        else:
            f = np.load(os.path.join(IO.RUNS, rid, 'all_domains.npz'))
            ref, src = f['logits'][f['domains'] == IO.SIX.index('IDRID')], 'runs all_domains.npz IDRID slice'
        res[rid] = dict(reference=src, n=len(paths), max_abs_logit_diff=float(np.abs(ref - lg).max()))
        print(rid, res[rid], flush=True)
        del net, clf
        torch.cuda.empty_cache()
    return res


def meta_table():
    rows = sorted(csv.DictReader(open(os.path.join(C.OUT, 'task1', 'images.csv'))), key=lambda r: r['image_id'])
    img_s, _ = C.serials()
    corrupt = {img_s[f] for f in C.CORRUPT}
    m = dict(image_id=np.array([r['image_id'] for r in rows]),
             patient_serial=np.array([r['patient_serial'] for r in rows]),
             stage=np.array([int(r['stage']) for r in rows], np.int64),
             pdr=np.array([r['pdr'] == 'True' for r in rows]),
             file_corrupt=np.array([r['image_id'] in corrupt for r in rows]))
    for s in C.SETS:
        m[f'reason_{s}'] = np.array([r[f'reason_{s}'] for r in rows])
        m[f'in_{s}'] = np.array([r[f'in_{s}'] == 'True' for r in rows])
    return m


def run():
    meta = meta_table()
    paths = [C.prep_path(i) for i in meta['image_id']]
    assert all(os.path.exists(p) for p in paths)
    recs = []
    for rid in IO.model_groups('backbones,gdrnet,single'):
        t = time.time()
        head, net, clf, tra, bs, ck, wpaths, heads = load(rid)
        feats, logits = infer(net, clf, tra, bs, paths)
        p, e = IO.probs_expected(logits, head)
        out = os.path.join(IO.OUT, rid, 'NMC.npz')
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez_compressed(out, images=np.array(paths), labels=meta['stage'], split=np.array(['nmc'] * len(paths)),
                            feats=feats, logits=logits, probs=p, expected=e, head=np.array(head),
                            checkpoint=np.array(ck), **heads, **meta)
        z = np.load(out)
        exd = float(np.abs((z['probs'].astype(np.float64) * np.arange(IO.K)).sum(1) - z['expected']).max())
        assert exd < 1e-4, (rid, exd)
        assert np.array_equal(z['image_id'], meta['image_id'])
        recs.append(dict(run_id=rid, head=head, checkpoint=ck, n=len(paths), path=out, expected_maxdiff=exd,
                         weights={w: IO.sha256(w) for w in wpaths}, seconds=round(time.time() - t, 1)))
        print(rid, 'n', len(paths), 'expected maxdiff', exd, f'{time.time() - t:.0f}s', flush=True)
        del net, clf
        torch.cuda.empty_cache()
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['verify', 'run'])
    a = ap.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES', '') != '', 'set CUDA_VISIBLE_DEVICES to one GPU'
    t0 = C.now()
    res = verify() if a.stage == 'verify' else run()
    man = dict(script=os.path.abspath(__file__), script_sha256=C.sha(os.path.abspath(__file__)),
               infer_outputs_sha256=C.sha(IO.__file__), gpu='CUDA_VISIBLE_DEVICES=' + os.environ.get('CUDA_VISIBLE_DEVICES', ''), start=t0, finish=C.now(),
               prep_manifest_sha256=C.sha(os.path.join(C.OUT, 'task4', 'prep_manifest.json')), result=res)
    os.makedirs(os.path.join(C.OUT, 'task4'), exist_ok=True)
    name = f'infer_{a.stage}_manifest.json'
    json.dump(man, open(os.path.join(C.OUT, 'task4', name), 'w'), indent=1)
    if a.stage == 'run':
        json.dump(man, open(os.path.join(IO.OUT, f'manifest_NMC_{time.strftime("%Y%m%d_%H%M%S")}.json'), 'w'), indent=1)
    print('done', C.now())


if __name__ == '__main__':
    main()
