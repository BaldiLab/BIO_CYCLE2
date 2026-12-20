#!/usr/bin/env python
"""Score the new BioCycle (methods/biocycle_new/models/<scheme>/<grid>.pt classifier + <grid>.period.pt period
network, trained by train_biocycle_new.py), following BioCycle.py's main(). Networks (since 2026-11-19):
FlattenPoolClassifier and FlattenPoolPeriod (flatten_pool trunk; the period network outputs the period only):

  input      constant_safe normalization of the OBSERVED values of each curve; missing time points are set to 0
             with mask 0, observed ones have mask 1 (BioCycle.py: traj.mean_norm placed at the observed time points)
  p-value    biological null (real non-rhythmic pituitary + U-2 OS curves, hourly 0-47 h, at the grid's time points),
             COMPLETE curves, constant_safe, all masks 1 (BioCycle.py scores its null with an all-ones mask even when
             the data have missing points); p = share of null scores strictly greater than the curve's score.
             Only the periodicity p-value (no replicate-scatter p-value: one value per time point).
             A curve whose observed values are all equal gets p = 1 (user 2026-11-30); const_<set> marks them.
  period     period network output (one unit), clipped to 20-28 h
  phase      manuscript: the phi maximizing sum_t ybar_t cos(2 pi t / period - phi) over the OBSERVED time points,
             values mean-centred (closed form phi = atan2(sum y sin, sum y cos)), radians in [0, 2 pi);
             saved as phase_radians_<set>; peak time in hours = phase * period / (2 pi), saved as phase_hours_<set>
             (until 2026-12-07 these keys were phase_<set> and lag_<set>; user: clearer names)
             (until 2026-11-19 the phase came from the network's sin/cos outputs)
  amplitude  BioCycle.py calculate_amplitudes: median over all pairs of time points of
             (difference of raw values) / (difference of cos(2 pi t / period - phase) + 1e-6), and the median of the
             absolute ratios if that is negative; observed time points only

Sets: labels (Kousha's labels, replicate means), labels_missing (the same with whole time points removed, data/labels keep10), heldout_new (the new-generator held-out test set, data/test_sets,
complete) and missing_new (the same set with 10% of time points removed, data/test_sets/*.missing10.tsv). labels_missing_bal: Kousha's labels with the balanced gap patterns (make_missing_patterns.py), outputs [genes, R].
Writes results/scores/biocycle_new/<scheme>/<grid>.npz with, per set,
<set> (score), p_<set>, period_<set> (hours), phase_radians_<set>, phase_hours_<set> (peak time), amp_<set>,
const_<set>; and null_bio.
"""
import csv
import json
import sys

import numpy as np
import torch

import common as c

NB = c.METHODS / 'biocycle_new'
sys.path.insert(0, str(NB))
sys.path.insert(0, str(NB / 'generators' / 'new'))
from src.model import FlattenPoolClassifier, FlattenPoolPeriod  # noqa: E402
from src.preprocessing import constant_safe  # noqa: E402
from utils.misc_utils import sin_cos_to_phase  # noqa: E402,F401  (kept for importers)

CFG = json.load(open(NB / 'config.json'))
SCHEMES = [CFG['main_scheme']]  # default: the main BC2 only (2026-11-30); --scheme for another model set
LO, HI = CFG['period_range_hours']
torch.set_num_threads(16)


def prepare(raw, keep=None):
    """[constant_safe of observed values (missing -> 0), mask]; keep = 0/1 array of observed points (None = all)."""
    raw = np.asarray(raw, dtype=np.float64)
    if keep is None:
        x = constant_safe(raw); mask = np.ones_like(x)
    else:
        mask = keep.astype(np.float64); x = np.zeros_like(raw)
        for k in np.unique(keep, axis=0):  # rows sharing one missing pattern are normalized together
            rows = np.all(keep == k, axis=1); obs = k.astype(bool)
            x[np.ix_(rows, obs)] = constant_safe(raw[np.ix_(rows, obs)])
    return np.concatenate((x, mask), axis=1).astype(np.float32)


def constant_rows(raw, keep=None):
    """True where every OBSERVED value of the curve is the same (keep = 0/1 observed points, None = all). BC2 rule
    (user 2026-11-30): a constant trajectory has no rhythm, so its P-value is 1 (p_<set> = 1; const_<set> saved so the
    combined P-value is also set to 1, bio_comparison.py)."""
    raw = np.asarray(raw, dtype=np.float64)
    obs = np.ones(raw.shape, dtype=bool) if keep is None else keep.astype(bool)
    lo = np.where(obs, raw, np.inf).min(axis=1); hi = np.where(obs, raw, -np.inf).max(axis=1)
    return hi - lo <= 0


def forward(model, x, batch=4096):
    with torch.inference_mode():
        return np.concatenate([model(torch.from_numpy(x[i:i + batch])).numpy() for i in range(0, len(x), batch)])


def cosine_fit_phase(raw, times, period, keep=None):
    """Manuscript phase: phi maximizing sum_t ybar_t cos(2 pi t / p - phi), observed points, mean-centred values."""
    t_all = np.asarray(times, dtype=np.float64); out = np.zeros(len(raw))
    for i in range(len(raw)):
        obs = slice(None) if keep is None else keep[i].astype(bool)
        y, t = np.asarray(raw[i], dtype=np.float64)[obs], t_all[obs]; y = y - y.mean(); w = 2.0 * np.pi * t / period[i]
        out[i] = np.mod(np.arctan2(np.sum(y * np.sin(w)), np.sum(y * np.cos(w))), 2.0 * np.pi)
    return out


def amplitudes(raw, times, period, phase, keep=None):
    """BioCycle.py calculate_amplitudes, on the observed time points."""
    t_all = np.asarray(times, dtype=np.float64); out = np.zeros(len(raw))
    for i in range(len(raw)):
        obs = slice(None) if keep is None else keep[i].astype(bool)
        y, t = raw[i][obs], t_all[obs]
        ref = np.cos(2.0 * np.pi / period[i] * t - phase[i])
        iu = np.triu_indices(len(y), 1)
        dy, dr = (y[:, None] - y[None, :])[iu], (ref[:, None] - ref[None, :])[iu]
        ratio = dy / (dr + 1e-6)
        amp = np.median(ratio)
        out[i] = np.median(np.abs(ratio)) if amp < 0 else amp
    return out


def read_mask(grid, gen, ids):
    with open(c.DATA / 'test_sets' / grid / f'{gen}.missing10.tsv') as f:
        rows = list(csv.reader(f, delimiter='\t'))
    assert [r[0] for r in rows[1:]] == list(ids)
    return np.array([[int(v) for v in r[1:]] for r in rows[1:]])


def main():
    # optional (2026-11-29): --scheme <name> --grids <g1,g2,...> scores one extra model set (models/<name>/) on the given
    # designs only, e.g. the manuscript's sherpa793_s1; without arguments: every configured scheme on every design
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--scheme'); ap.add_argument('--grids')
    a = ap.parse_args()
    schemes = [a.scheme] if a.scheme else SCHEMES
    grids = a.grids.split(',') if a.grids else c.ALL_IDS
    missing = [f'{s}/{g}{m}' for s in schemes for g in grids for m in ('.pt', '.period.pt')
               if not (NB / 'models' / s / f'{g}{m}').exists()]
    if missing:
        sys.exit(f'{len(missing)} new BioCycle networks are not trained yet (run: bash run_all.sh --train-new), '
                 f'e.g. {missing[0]}')
    for scheme in schemes:
        out = c.RESULTS / 'scores' / 'biocycle_new' / scheme; out.mkdir(parents=True, exist_ok=True)
        for grid in grids:  # default: 8 even grids + uneven designs (data/grids_uneven.tsv)
            n, times = len(c.TIMES[grid]), c.TIMES[grid]
            nets = {}
            for name, cls, f in (('cls', FlattenPoolClassifier, f'{grid}.pt'), ('per', FlattenPoolPeriod, f'{grid}.period.pt')):
                nets[name] = cls(n)
                nets[name].load_state_dict(torch.load(NB / 'models' / scheme / f, map_location='cpu', weights_only=True), strict=True)
                nets[name].eval()
            res = {'null_bio': forward(nets['cls'], prepare(c.bio_null(grid)))[:, 0].astype(np.float64)}
            lab = grid in c.LABEL_IDS  # synthetic-only designs (no labels): synthetic sets only
            sets = {'labels': (c.labels_set(grid)[2], None),
                    'labels_missing': (c.labels_set(grid)[2], c.labels_mask(grid))} if lab else {}  # whole time points removed
            ids, _, raw, _ = c.synthetic_set(grid)
            sets['heldout_new'] = (raw, None)
            sets['missing_new'] = (raw, read_mask(grid, c.GENERATOR, ids))
            # balanced missing-data test (since 2026-11-22): every gap pattern of make_missing_patterns.py; outputs
            # are [trajectories, R] (one column per pattern)
            for key, kind, raw in ((('labels_missing_bal', 'labels', c.labels_set(grid)[2]),) if lab else ()):  # labels only (synthetic: one random pattern per curve)
                pids, keepR = c.missing_patterns(kind, grid)
                cols = {f: [] for f in ('s', 'p', 'per', 'ph', 'lag', 'amp', 'const')}
                for r in range(keepR.shape[1]):
                    kr = keepR[:, r]; x = prepare(raw, kr)
                    s = forward(nets['cls'], x)[:, 0].astype(np.float64); cr = constant_rows(raw, kr)
                    per = np.clip(forward(nets['per'], x).astype(np.float64), LO, HI)
                    ph = cosine_fit_phase(raw, times, per, kr)
                    for f, v in (('s', s), ('p', np.where(cr, 1.0, c.pval(s, res['null_bio']))), ('const', cr), ('per', per), ('ph', ph), ('lag', ph * per / (2 * np.pi)),
                                 ('amp', amplitudes(raw, times, per, ph, kr) if kind == 'synthetic' else np.zeros(len(raw)))):
                        cols[f].append(v)
                st = {f: np.stack(v, axis=1) for f, v in cols.items()}
                res.update({key: st['s'], f'p_{key}': st['p'], f'period_{key}': st['per'], f'phase_radians_{key}': st['ph'],
                            f'phase_hours_{key}': st['lag'], f'amp_{key}': st['amp'], f'const_{key}': st['const']})
            for key, (raw, keep) in sets.items():
                x = prepare(raw, keep)
                s = forward(nets['cls'], x)[:, 0].astype(np.float64)
                per = np.clip(forward(nets['per'], x).astype(np.float64), LO, HI)
                ph = cosine_fit_phase(raw, times, per, keep)
                cr = constant_rows(raw, keep)
                res.update({key: s, f'p_{key}': np.where(cr, 1.0, c.pval(s, res['null_bio'])), f'const_{key}': cr, f'period_{key}': per, f'phase_radians_{key}': ph,
                            f'phase_hours_{key}': ph * per / (2 * np.pi), f'amp_{key}': amplitudes(raw, times, per, ph, keep)})
            np.savez_compressed(out / f'{grid}.npz', **res)
            print(f'{scheme} {grid}: null mean score {res["null_bio"].mean():.3f}; '
                  + (f'labels p<.05 share {(res["p_labels"] < .05).mean():.3f}' if lab else 'synthetic only'), flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
