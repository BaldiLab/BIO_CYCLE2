"""Shared configuration of the recipe test (2026-11-27, user's design).

Three new BC2 training recipes, identical except for the slope of the near-flat aperiodic type:
  - 5,000,000 training curves (2.5M periodic + 2.5M aperiodic), each seen once (10,000 updates of 500)
  - aperiodic types: white noise, AR(1), Gaussian process, near-flat (slope ~ U(-s, s) per hour, with the usual
    noise and outliers); the linear and the old flat type (exactly constant, identical after normalization) removed
  - periodic types: the 7 of the benchmark + combined cosines (cosine2)
  - period network trained on the same data: the 250 periodic curves of each 500-curve batch of the p-value network,
    same missing-time-point rule (0..ceil(0.3 n) points removed, normalized on observed points)
  s = 0.01, 0.02, 0.05 -> runs R001, R002, R005.
Each run has its own synthetic test set made with its own generator (t001, t002, t005); the baseline (benchmark recipe,
models of ../training_variants), the benchmark BC2 model, BC 2016, ARSER, JTK and LS are scored on every test set.
Labels: every model. Everything is written inside recipe_test/; benchmark/ and training_variants/ are only read
(except the baseline networks of seed 5, which are trained with training_variants' own scripts if missing).
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
BENCH = ROOT / 'benchmark'
TVAR = ROOT / 'training_variants'
sys.path.insert(0, str(BENCH / 'scripts'))
import common as c  # noqa: E402

SMOKE = os.environ.get('RT_SMOKE') == '1'
OUT = HERE / 'smoke' if SMOKE else HERE
STREAMS, MODELS, SCORES = OUT / 'work' / 'streams', OUT / 'models', OUT / 'scores'
TESTS, VIEWS, RESULTS, LOGS = OUT / 'test_sets', OUT / 'work' / 'views', OUT / 'results', OUT / 'logs'
DESIGNS = ['every4h_x6_0-20', 'u6b_0-24'] if SMOKE else list(c.FIG_SYNTH_IDS)
NSEEDS = 5
TILTS = {'001': 0.01, '002': 0.02, '005': 0.05}
RUNS = {f'R{k}': dict(tilt=v, test=f't{k}') for k, v in TILTS.items()}
POOLS = 2 if SMOKE else 50          # pools of 100,000 curves: 50 -> 5M curves
UPDATES = 100 if SMOKE else 10_000  # 10,000 updates x 5 blocks of 100 = 50,000 blocks = one pass over 5M curves
TEST_SEED, MASK_SEED = 9001, 9101   # as the benchmark test sets


def seeds(s):
    """Same seed numbers as training_variants (the baseline networks there use them)."""
    return dict(cls_gen=41000 + s, cls_sampler=42000 + s, init=45000 + s, python=46000 + s, mask=47000 + s,
                per_init=48000 + s, per_mask=49000 + s)


def stream_path(run, design, s):
    return STREAMS / f'seed{s}' / run / f'{design}.f64'


def model_path(run, design, s, kind):
    if run == 'baseline':
        return TVAR / 'models' / 'baseline' / f'seed{s}' / (f'{design}.period.pt' if kind == 'per' else f'{design}.pt')
    if run == 'bench':
        m = BENCH / 'methods' / 'biocycle_new' / 'models' / 'new_generator_no_noise_b500_gapC'
        return m / (f'{design}.period.pt' if kind == 'per' else f'{design}.pt')
    return MODELS / run / f'seed{s}' / (f'{design}.period.pt' if kind == 'per' else f'{design}.pt')


def score_path(run, design, s, test):
    """run 'bench' has no seed (s = 0)."""
    return SCORES / test / run / f'seed{s}' / f'{design}.npz'


def data_view(test):
    """A folder that looks like benchmark/data, with test_sets = this test set (labels, nulls: the benchmark's)."""
    v = VIEWS / f'data_{test}'
    v.mkdir(parents=True, exist_ok=True)
    for name, src in (('labels', BENCH / 'data' / 'labels'), ('nulls', BENCH / 'data' / 'nulls'), ('test_sets', TESTS / test)):
        dst = v / name
        if not dst.is_symlink():
            try:
                dst.symlink_to(src)
            except FileExistsError:  # created at the same moment by another task
                pass
    return v


def use_test(test):
    """Point the benchmark code (common.DATA) at this test set."""
    c.DATA = data_view(test)
