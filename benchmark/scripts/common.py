"""Shared paths, data loaders and metrics. Every path is inside this benchmark folder."""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
METHODS = ROOT / 'methods'
RESULTS = ROOT / 'results'
WORK = ROOT / 'work'

with open(DATA / 'grids.tsv') as _f:
    _GRIDS = list(csv.DictReader(_f, delimiter='\t'))
GRID_IDS = [g['grid'] for g in _GRIDS]
TIMES = {g['grid']: [float(t) for t in g['times_hours'].split(',')] for g in _GRIDS}
# uneven sampling designs of Kousha's labels (added 2026-11-20); GRID_IDS stays the 8 even grids
with open(DATA / 'grids_uneven.tsv') as _f:
    _UNEVEN = list(csv.DictReader(_f, delimiter='\t'))
UNEVEN_IDS = [g['grid'] for g in _UNEVEN]
UNEVEN_SOURCE = {g['grid']: g['source_grid'] for g in _UNEVEN}  # grid name of these items in the labeling database
TIMES.update({g['grid']: [float(t) for t in g['times_hours'].split(',')] for g in _UNEVEN})
ALL_IDS = GRID_IDS + UNEVEN_IDS
# synthetic-only designs (added 2026-11-23, user): no source_grid in grids_uneven.tsv, so no labeled data; they get
# networks, held-out test sets and every method's synthetic scores, and are skipped by every labels step
SYNTH_ONLY_IDS = [g['grid'] for g in _UNEVEN if not (g.get('source_grid') or '').strip()]
LABEL_IDS = [g for g in ALL_IDS if g not in SYNTH_ONLY_IDS]  # grids / designs with Kousha's labels
UNEVEN_BIO_IDS = [g for g in UNEVEN_IDS if g != 'u4_0-8' and g not in SYNTH_ONLY_IDS]  # biological tables: 0,2,4,8 h has no periodic label (user 2026-11-20)
# figures (user 2026-11-23): one figure per test with these even grids and uneven designs together; synthetic figures
# also show the two synthetic-only designs
FIG_BIO_IDS = ['every6h_x4_0-18', 'every4h_x6_0-20', 'every3h_x8_0-21', 'every6h_x8_0-42', 'every4h_x12_0-44',
               'u11_0-44', 'u8_0-24']
FIG_SYNTH_IDS = FIG_BIO_IDS + SYNTH_ONLY_IDS
GENERATOR = 'new_generator'  # synthetic test sets: new (Python) generator only (user decision 2026-11-19)
LABEL = {'every6h_x4_0-18': '6 h × 4', 'every4h_x6_0-20': '4 h × 6', 'every3h_x8_0-21': '3 h × 8',
         'every2h_x12_0-22': '2 h × 12', 'every6h_x8_0-42': '6 h × 8', 'every4h_x12_0-44': '4 h × 12',
         'every2h_x24_0-46': '2 h × 24', 'every1h_x48_1-48': '1 h × 48'}
LABEL.update({g['grid']: g['label'] for g in _UNEVEN})


def labels_set(grid):
    """Kousha's labeled genes on one grid: ids, labels (1 periodic, 0 not, -1 unsure), replicate means (genes x times)."""
    d = np.load(DATA / 'labels' / f'{grid}.npz')
    assert d['times_hours'].tolist() == TIMES[grid]
    return d['ids'].astype(str), d['labels'].astype(int), d['raw'].astype(np.float64)


def labels_mask(grid):
    """keep10 of data/labels/<grid>.npz: genes x time points, 0 = whole time point removed (missing-time-point analysis)."""
    return np.load(DATA / 'labels' / f'{grid}.npz')['keep10'].astype(int)


def missing_patterns(kind, grid):
    """Balanced gap patterns (make_missing_patterns.py): ids and keep [trajectories, R, n]; kind 'labels' or 'synthetic'."""
    f = DATA / 'labels' / f'{grid}.missing_balanced.npz' if kind == 'labels' else DATA / 'test_sets' / grid / f'{GENERATOR}.missing_balanced.npz'
    z = np.load(f)
    return z['ids'].astype(str), z['keep'].astype(int)


def synthetic_set(grid, gen=GENERATOR):
    """The held-out synthetic test set of one grid (data/test_sets, generator seed 9001, separate from the training
    streams): ids, times, values (one per time point), is_periodic (bool)."""
    folder = DATA / 'test_sets' / grid
    with open(folder / f'{gen}.input.tsv') as f:
        rows = list(csv.reader(f, delimiter='\t'))
    times = [float(t) for t in rows[0][1:]]
    assert [t - times[0] for t in times] == TIMES[grid], (grid, gen, times)
    ids = [r[0] for r in rows[1:]]
    raw = np.array([[float(v) for v in r[1:]] for r in rows[1:]])
    with open(folder / f'{gen}.labels.tsv') as f:
        lab = {r['ID']: r['IS_PERIODIC'].strip().lower() == 'true' for r in csv.DictReader(f, delimiter='\t')}
    return ids, times, raw, np.array([lab[i] for i in ids])


def bio_null(grid):
    """Real non-rhythmic curves (hourly 0-47 h) taken at the grid's time points."""
    return bio_null_at(TIMES[grid])


def bio_null_at(times):
    """Real non-rhythmic curves (hourly 0-47 h) at the given times (hours). Whole hours are taken as they are; a time
    between two whole hours (e.g. 2.5 h) is linearly interpolated between them (user 2026-11-30). Times after 47 h
    continue with another copy of the 0-47 h curve (48 h -> 0 h, 49 h -> 1 h, ...; user 2026-12-02), so designs of any
    length are supported; times up to 47 h give exactly the values of before."""
    # BC_ALPHA_NULL (2026-12-01): another null file of the same format, e.g. the null reselected with the current
    # 1 h x 48 network (alpha_null_v2/); unset = the original 56,532 curves
    import os
    bio = np.load(os.environ.get('BC_ALPHA_NULL') or (DATA / 'nulls' / 'bio_hourly.npy'))
    assert bio.shape[1] == 48
    t = np.asarray(times, dtype=float)
    if t.min() < 0:
        raise ValueError(f'times must be >= 0 h, got {t.min()}')
    n = bio.shape[1]
    lo = np.floor(t).astype(int); w = t - lo; hi = (lo + 1) % n; lo = lo % n   # repeated 0-47 h curve
    return bio[:, lo] * (1 - w) + bio[:, hi] * w   # w = 0 (whole hours): exactly the hourly values


def auc(y, score):
    """AUC of score for boolean labels y; ties count half."""
    r = rankdata(score); m = y.sum(); n = len(y) - m
    return float((r[y].sum() - m * (m + 1) / 2) / (m * n))


def pval(score, null):
    """Share of null scores strictly greater than the score."""
    null = np.sort(null)
    return 1 - np.searchsorted(null, score, side='right') / len(null)
