#!/usr/bin/env python
"""Training sets and synthetic test sets of the recipe test.

  stream <run> <design> <seed>  training set: POOLS pools of 100,000 curves (50,000 periodic first, generated in calls
        of 50 per class; then 1,000 blocks of 50 periodic + 50 aperiodic drawn without replacement inside a block), as
        benchmark make_data_biocycle_new.py; float64 [blocks, 100, n+3] = values, label, period, phase (NaN aperiodic)
  test <test> <design>          held-out test set of that run's generator: 100 x [get_data(50 periodic), get_data(50
        aperiodic)] with seed 9001, written in the benchmark format (new_generator.input.tsv / .labels.tsv) plus the
        missing-time-point mask (seed 9101, per curve ceil(0.1 n) distinct time points removed: new_generator.missing10.tsv)
"""
import math
import sys

import numpy as np

import gen2
import rt

POOL, BLOCKS, BS = 100_000, 1000, 100


def times_of(design):
    return [int(t) if float(t).is_integer() else float(t) for t in rt.c.TIMES[design]]


def stream(run, design, s):
    out = rt.stream_path(run, design, s)
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tilt = rt.RUNS[run]['tilt']; t = times_of(design); n = len(t); sd = rt.seeds(s)
    np.random.seed(sd['cls_gen']); sampler = np.random.RandomState(sd['cls_sampler'])
    part = out.with_suffix('.partial')
    with open(part, 'wb') as f:
        for _ in range(rt.POOLS):
            pos = [gen2.get_data(t, 50, 'periodic', tilt) for _ in range(POOL // 2 // 50)]
            neg = [gen2.get_data(t, 50, 'aperiodic', tilt) for _ in range(POOL // 2 // 50)]
            v = np.concatenate([x['waves'] for x in pos + neg]); half = POOL // 2
            lab = np.r_[np.ones(half), np.zeros(half)]
            per = np.r_[np.concatenate([x['periods'] for x in pos]), np.full(half, np.nan)]
            ph = np.r_[np.concatenate([x['phases'] for x in pos]), np.full(half, np.nan)]
            assert v.shape == (POOL, n) and np.isfinite(v).all()
            for _ in range(BLOCKS):
                sel = np.concatenate((sampler.choice(np.arange(half), 50, replace=False),
                                      sampler.choice(np.arange(half, POOL), 50, replace=False)))
                np.column_stack((v[sel], lab[sel], per[sel], ph[sel])).astype('<f8').tofile(f)
    part.rename(out)


def test(test, design):
    run = 'R' + test[1:]; tilt = rt.RUNS[run]['tilt']
    folder = rt.TESTS / test / design
    if (folder / 'new_generator.missing10.tsv').exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    t = times_of(design); n = len(t)
    np.random.seed(rt.TEST_SEED)
    pos, neg = [], []
    for _ in range(100):
        pos.append(gen2.get_data(t, 50, 'periodic', tilt)); neg.append(gen2.get_data(t, 50, 'aperiodic', tilt))
    d = pos + neg
    values = np.concatenate([x['waves'] for x in d]); labels = np.r_[np.ones(5000), np.zeros(5000)]
    meta = {k: np.concatenate([x[k + 's'] for x in d]) for k in ('period', 'phase', 'amplitude', 'offset')}
    wave = sum((list(x['wave_types']) for x in d), [])
    assert values.shape == (10000, n) and np.isfinite(values).all()
    ids = [f'{test}_s{rt.TEST_SEED}_{i + 1:05d}' for i in range(len(values))]
    header = 'ID\t' + '\t'.join(f'{float(x)!r}' for x in t) + '\n'
    with open(folder / 'new_generator.input.tsv', 'w') as f:
        f.write(header)
        for i, row in zip(ids, values):
            f.write(i + '\t' + '\t'.join(repr(float(v)) for v in row) + '\n')
    with open(folder / 'new_generator.labels.tsv', 'w') as f:
        f.write('ID\tIS_PERIODIC\tPERIOD\tPHASE\tAMPLITUDE\tOFFSET\tWAVE_TYPE\n')
        for i, y, per, ph, amp, off, w in zip(ids, labels, meta['period'], meta['phase'], meta['amplitude'], meta['offset'], wave):
            f.write(f'{i}\t{bool(y)}\t{float(per)!r}\t{float(ph)!r}\t{float(amp)!r}\t{float(off)!r}\t{w}\n')
    rng = np.random.RandomState(rt.MASK_SEED); k = max(1, math.ceil(0.1 * n - 1e-9))
    part = folder / 'new_generator.missing10.partial'
    with open(part, 'w') as f:
        f.write(header)
        for i in ids:
            keep = np.ones(n, dtype=int); keep[rng.choice(n, k, replace=False)] = 0
            f.write(i + '\t' + '\t'.join(map(str, keep)) + '\n')
    part.rename(folder / 'new_generator.missing10.tsv')


if __name__ == '__main__':
    if sys.argv[1] == 'stream':
        stream(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        test(sys.argv[2], sys.argv[3])
    print('done')
