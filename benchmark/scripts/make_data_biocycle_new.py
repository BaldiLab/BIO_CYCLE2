#!/usr/bin/env python
"""Generate the new BioCycle's training data and its held-out synthetic test sets (new Python generator only; the
old R generator was archived on 2026-11-19, ../benchmark_archive_20261119/).

1. Classifier training stream (per generator x grid), same procedure as Luoyuan's delivered runs:
   pools of 100,000 curves (50,000 periodic first, then 50,000 aperiodic), generator seed 2739;
     new: 1,000 x [get_data(times, 50, 'periodic', period_range=(20, 28)), get_data(times, 50, 'aperiodic')]
   each pool feeds 1,000 batches; each batch = 50 periodic + 50 aperiodic drawn without replacement inside the
   batch by NumPy RandomState(5830). 10 pools -> 10,000 batches of 100.
   -> work/biocycle_new/streams/<generator>/<grid>.f64 (float64 [10000, 100, n+1]: raw values, label)

2. Period-network training stream (per generator x grid): periodic curves only (BioCycle.py trains its period
   network on periodic data only), pools of 100,000 periodic curves, generator seed 3739, 100 curves per batch
   drawn without replacement inside the batch by RandomState(6830).
     new: 1,000 x get_data(times, 100, 'periodic', period_range=(20, 28)) per pool (BioCycle.py's per-batch call)
   -> work/biocycle_new/streams/<generator>/<grid>.period.f64 (float64 [10000, 100, n+2]: raw values, period, phase)

3. Held-out test sets (per generator x grid): 5,000 periodic + 5,000 aperiodic from the SAME generator code with a
   DIFFERENT generator seed (9001), one raw value per time point, no extra noise.
     100 x [get_data(50 periodic), get_data(50 aperiodic)].
   -> data/test_sets/<grid>/<generator>_generator.input.tsv
      data/test_sets/<grid>/<generator>_generator.labels.tsv  (ID, IS_PERIODIC, PERIOD, PHASE, AMPLITUDE, OFFSET,
                                                               WAVE_TYPE; phase in radians: cos(2 pi t / PERIOD - PHASE))
   Check: no test curve is identical to any curve of either training stream of the same generator and grid.

4. Missing time points: for each test set a mask, seed 9101, per curve ceil(0.1 n) distinct time points removed
   uniformly at random (since 2026-11-22; before: max(1, round(0.1 n))). Rewrite only the masks: --only masks.
   -> data/test_sets/<grid>/<generator>_generator.missing10.tsv (ID + one 0/1 column per time point; 0 = removed)

  python scripts/make_data_biocycle_new.py                 # everything
  python scripts/make_data_biocycle_new.py --only tests    # only the test sets + masks (needs the streams for the check)
  python scripts/make_data_biocycle_new.py --grids u16a_0-23,u8_0-24   # specific grids, e.g. the uneven designs (data/grids_uneven.tsv)
"""
import argparse
import json
import math
import sys

import numpy as np

import common as c

NB = c.METHODS / 'biocycle_new'
CFG = json.load(open(NB / 'config.json'))
TR, PT, TS = CFG['training'], CFG['period_training'], CFG['test_sets']
PERIODS = tuple(CFG['period_range_hours'])
STREAMS = c.WORK / 'biocycle_new' / 'streams'
TESTS = c.DATA / 'test_sets'
sys.path.insert(0, str(NB / 'generators' / 'new'))
from utils import data_utils  # noqa: E402  (generators/new/utils)

def gen_times(grid):
    return [int(t) if float(t).is_integer() else float(t) for t in c.TIMES[grid]]


def new_calls(times, calls, periodic_only=False):
    """New generator, current NumPy RNG state. Default: calls x [get_data(50 periodic), get_data(50 aperiodic)]
    (original call order), periodic rows first. periodic_only: calls x get_data(100 periodic)."""
    if periodic_only:
        d = [data_utils.get_data(times, 100, 'periodic', period_range=PERIODS) for _ in range(calls)]
        labels = np.ones(100 * calls)
    else:
        pos, neg = [], []
        for _ in range(calls):
            pos.append(data_utils.get_data(times, 50, 'periodic', period_range=PERIODS))
            neg.append(data_utils.get_data(times, 50, 'aperiodic'))
        d = pos + neg
        labels = np.r_[np.ones(50 * calls), np.zeros(50 * calls)]
    values = np.concatenate([x['waves'] for x in d]).astype('<f8')
    meta = {k: np.concatenate([x[k + 's'] for x in d]) for k in ('period', 'phase', 'amplitude', 'offset')}
    meta['wave'] = sum((list(x['wave_types']) for x in d), [])
    return values, labels, meta


def pools_for(gen, times, seed, periodic_only):
    """Yield pools of TR['pool_size'] curves: (values [size, n], labels, period, phase); RNG carries over."""
    n, pools, size = len(times), TR['steps'] // TR['steps_per_pool'], TR['pool_size']
    assert gen == 'new', 'new generator only'
    np.random.seed(seed)
    for _ in range(pools):
        v, y, m = new_calls(times, size // 100, periodic_only)
        yield v, y, m['period'], m['phase']


def write_stream(gen, grid, period):
    """Classifier stream (period=False) or period-network stream (period=True)."""
    times = gen_times(grid); n = len(times)
    out = STREAMS / gen / (f'{grid}.period.f64' if period else f'{grid}.f64')
    if out.exists():
        print('exists', out, flush=True); return
    out.parent.mkdir(parents=True, exist_ok=True)
    sampler = np.random.RandomState(PT['sampler_seed'] if period else TR['sampler_seed'])
    size, half = TR['pool_size'], TR['pool_size'] // 2
    part = out.with_suffix('.partial')
    with open(part, 'wb') as f:
        for p, (values, labels, per, ph) in enumerate(pools_for(gen, times, PT['generator_seed'] if period else
                                                                TR['generator_seed'], period)):
            assert values.shape == (size, n) and np.isfinite(values).all()
            if period:
                assert (labels == 1).all() and np.isfinite(per).all() and np.isfinite(ph).all()
                for _ in range(TR['steps_per_pool']):
                    sel = sampler.choice(size, TR['batch_size'], replace=False)
                    np.column_stack((values[sel], per[sel], ph[sel])).astype('<f8').tofile(f)
            else:
                assert (labels[:half] == 1).all() and (labels[half:] == 0).all()
                for _ in range(TR['steps_per_pool']):
                    sel = np.concatenate((sampler.choice(np.arange(half), TR['periodic_per_batch'], replace=False),
                                          sampler.choice(np.arange(half, size), TR['batch_size'] - TR['periodic_per_batch'],
                                                         replace=False)))
                    np.column_stack((values[sel], labels[sel])).astype('<f8').tofile(f)
            print(f'{gen} {grid}: {"period" if period else "classifier"} pool {p + 1}', flush=True)
    part.rename(out)


def write_test_set(gen, grid):
    times = gen_times(grid); n = len(times)
    assert TS['generator_seed'] not in (TR['generator_seed'], PT['generator_seed'])
    size = TS['periodic'] + TS['aperiodic']; assert TS['periodic'] == TS['aperiodic']
    assert gen == 'new', 'new generator only'
    np.random.seed(TS['generator_seed'])
    values, labels, meta = new_calls(times, size // 100)
    assert values.shape == (size, n) and np.isfinite(values).all() and labels.sum() == TS['periodic']
    # no test curve may be a training curve (classifier or period stream)
    seen = set()
    for name, width in ((f'{grid}.f64', n + 1), (f'{grid}.period.f64', n + 2)):
        train = np.ascontiguousarray(np.fromfile(STREAMS / gen / name, dtype='<f8').reshape(-1, width)[:, :n])
        seen.update(r.tobytes() for r in train)
    overlap = sum(r.tobytes() in seen for r in np.ascontiguousarray(values))
    print(f'{gen} {grid}: test set {size} curves, identical to a training curve: {overlap}', flush=True)
    assert overlap == 0, 'test curves overlap the training curves'
    folder = TESTS / grid; folder.mkdir(parents=True, exist_ok=True)
    ids = [f'{gen}_generator_s{TS["generator_seed"]}_{i + 1:05d}' for i in range(size)]
    header = 'ID\t' + '\t'.join(f'{float(t)!r}' for t in times) + '\n'
    with open(folder / f'{gen}_generator.input.tsv', 'w') as f:
        f.write(header)
        for i, row in zip(ids, values):
            f.write(i + '\t' + '\t'.join(repr(float(v)) for v in row) + '\n')
    with open(folder / f'{gen}_generator.labels.tsv', 'w') as f:
        f.write('ID\tIS_PERIODIC\tPERIOD\tPHASE\tAMPLITUDE\tOFFSET\tWAVE_TYPE\n')
        for i, y, per, ph, amp, off, w in zip(ids, labels, meta['period'], meta['phase'], meta['amplitude'],
                                              meta['offset'], meta['wave']):
            f.write(f'{i}\t{bool(y)}\t{float(per)!r}\t{float(ph)!r}\t{float(amp)!r}\t{float(off)!r}\t{w}\n')
    write_masks(grid, gen, ids, times)


def write_masks(grid, gen, ids, times):
    """Missing time points: per curve k = ceil(0.1 n) distinct time points removed uniformly at random (seed 9101;
    since 2026-11-22: ceil, was max(1, round(0.1 n)); old masks in ../benchmark_archive_20261119/results_before_balanced_missing_20261122/)."""
    n = len(times); ms = TS['missing']; rng = np.random.RandomState(ms['seed'])
    k = max(1, math.ceil(ms['fraction'] * n - 1e-9))
    header = 'ID\t' + '\t'.join(f'{float(t)!r}' for t in times) + '\n'
    with open(TESTS / grid / f'{gen}_generator.missing10.tsv', 'w') as f:
        f.write(header)
        for i in ids:
            keep = np.ones(n, dtype=int); keep[rng.choice(n, k, replace=False)] = 0
            f.write(i + '\t' + '\t'.join(map(str, keep)) + '\n')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--only', choices=['streams', 'tests', 'masks'])
    ap.add_argument('--grids', default=','.join(c.GRID_IDS), help='comma-separated; default the 8 even grids (uneven: c.UNEVEN_IDS)')
    a = ap.parse_args()
    c.WORK.mkdir(parents=True, exist_ok=True)
    gens = sorted({s['generator'] for s in CFG['schemes'].values() if s['generator'] != 'r005'})  # r005: scripts/train_biocycle_r005.sh
    for gen in gens:
        for grid in a.grids.split(','):
            if a.only not in ('tests', 'masks'):
                write_stream(gen, grid, period=False)
                write_stream(gen, grid, period=True)
            if a.only == 'masks':  # only rewrite the missing-time-point masks of the existing test sets
                ids, times = c.synthetic_set(grid, f'{gen}_generator')[:2]
                write_masks(grid, gen, ids, [t - times[0] for t in times]); print(grid, 'masks rewritten', flush=True)
            elif a.only != 'streams':
                write_test_set(gen, grid)
    print('done', flush=True)


if __name__ == '__main__':
    main()
