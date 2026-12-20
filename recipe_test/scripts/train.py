#!/usr/bin/env python
"""Train one network of the recipe test on ONE device (CUDA_VISIBLE_DEVICES=<gpu>). The loop is the benchmark's
(scripts/train_biocycle_new.py, scheme new_generator_no_noise_b500_gapC), with:
  cls: 10,000 updates of 500 curves = 5 consecutive blocks of the 5M-curve training set (one pass); MSE; Adam lr
       1e-3 * sqrt(5), decay 0.99996^5 per update; dropout 0; gaps method C (randint(0, ceil(0.3 n) + 1) positions,
       with replacement, removed; curve normalized on its observed points).
  per: the SAME 5 blocks per update, periodic rows only (250 curves), same 10,000 updates (one pass over the 2.5M
       periodic curves); Huber (delta 1 h) on the period; dropout 0.05; gaps method C; learning rate and decay of the
       benchmark period recipe scaled to batch 250 by the benchmark's rule (lr x sqrt(B / 100), decay^(B / 100)):
       5.705e-4 * sqrt(2.5), 0.9999972118^2.5.
  python train.py <run> <cls|per> <design> <seed>
"""
import json
import math
import os
import random
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

import rt  # noqa: E402
import json as _json  # noqa: E402

sys.path.insert(0, str(rt.c.METHODS / 'biocycle_new'))
from src.model import FlattenPoolClassifier, FlattenPoolPeriod  # noqa: E402
from src.preprocessing import constant_safe  # noqa: E402

CFG = _json.load(open(rt.c.METHODS / 'biocycle_new' / 'config.json'))
TR, PT = CFG['training'], CFG['period_training']
BS, NB = 100, 5  # blocks of 100, 5 blocks per update


def main():
    run, kind, design, s = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    n = len(rt.c.TIMES[design]); period = kind == 'per'
    out = rt.model_path(run, design, s, kind)
    if out.exists():
        print('exists', out); return
    out.parent.mkdir(parents=True, exist_ok=True)
    spath = rt.stream_path(run, design, s); blocks = rt.POOLS * 1000
    stream = np.memmap(spath, dtype='<f8', mode='r', shape=(blocks, BS, n + 3))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if dev.startswith('cuda'):
        torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    torch.set_num_threads(1)
    sd = rt.seeds(s)
    random.seed(sd['python']); np.random.seed(sd['python'])
    torch.manual_seed(sd['per_init'] if period else sd['init']); torch.cuda.manual_seed_all(sd['per_init'] if period else sd['init'])
    device = torch.device(dev)
    model = (FlattenPoolPeriod(n, dropout=PT['dropout']) if period else FlattenPoolClassifier(n, dropout=0.0)).to(device)
    mask_rng = np.random.RandomState(sd['per_mask'] if period else sd['mask'])
    max_drop = int(math.ceil(0.3 * n)) + 1
    if period:
        lr0, decay = PT['learning_rate'] * math.sqrt(2.5), PT['learning_rate_decay_per_update'] ** 2.5
    else:
        lr0, decay = TR['learning_rate'] * math.sqrt(5), TR['learning_rate_decay_per_update'] ** 5
    optimizer = torch.optim.Adam(model.parameters(), lr=lr0)
    criterion = nn.HuberLoss(delta=1.0) if period else nn.MSELoss()
    model.train(); started = time.time(); loss = None
    for itr in range(rt.UPDATES):
        for g in optimizer.param_groups:
            g['lr'] = lr0 * decay ** itr
        block = np.concatenate([np.array(stream[(itr * NB + j) % blocks], copy=True) for j in range(NB)])
        raw = block[:, :n]
        if period:
            keep = block[:, n] == 1
            raw, per = raw[keep], block[keep, n + 1]
            assert np.isfinite(per).all()
            y = per.astype(np.float32)
        else:
            y = block[:, n:n + 1].astype(np.float32)
        x = constant_safe(raw)
        counts = mask_rng.randint(0, max_drop, size=len(raw))
        positions = mask_rng.choice(n, size=int(counts.sum()), replace=True)
        mask = np.ones_like(x); at = 0
        for row, k in enumerate(counts):
            sel = positions[at:at + k]; mask[row, sel] = 0; x[row, sel] = 0; at += k
            if k:
                o = mask[row].astype(bool); x[row] = 0; x[row, o] = constant_safe(raw[row:row + 1, o])[0]
        inputs = np.concatenate((x, mask), axis=1).astype(np.float32)
        optimizer.zero_grad()
        loss = criterion(model(torch.tensor(inputs, device=device)), torch.tensor(y, device=device))
        loss.backward(); optimizer.step()
        if itr % 2000 == 0:
            print(f'{run} {kind} {design} seed{s} update {itr}: loss {loss.item():.4f} ({time.time() - started:.0f}s)', flush=True)
    model.eval()
    part = out.with_suffix('.partial'); torch.save(model.state_dict(), part); part.rename(out)
    json.dump(dict(run=run, kind=kind, design=design, seed=s, stream=str(spath), batch_curves=int(len(raw)),
                   updates=rt.UPDATES, lr0=lr0, decay=decay, final_loss=float(loss.item()),
                   seconds=time.time() - started, seeds=sd), open(out.with_suffix('.json'), 'w'), indent=1)
    print(f'{run} {kind} {design} seed{s}: done, {time.time() - started:.0f}s', flush=True)


if __name__ == '__main__':
    main()
