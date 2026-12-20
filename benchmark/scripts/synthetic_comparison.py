#!/usr/bin/env python
"""Compare five methods on the synthetic held-out test set (data/test_sets: new Python generator, generator seed 9001,
separate from every training stream; 5,000 periodic + 5,000 aperiodic per grid), complete and with 10% of time points
removed.

Methods: ARSER, JTK_CYCLE, Lomb-Scargle (MetaCycle 1.2.0, meta2d 20-28 h), BioCycle 2016 (its own trained networks and
own synthetic null), new BioCycle (flatten_pool networks trained on the new generator; biological null; period from
the period-only network). The synthetic curves have one value per time point
(no replicates), so the new BioCycle's p-value is the periodicity p-value alone (no p-value combination).
Missing time points: ARSER and BioCycle 2016 cannot handle them and are left out (as in the BioCycle paper).

p-value metrics (all curves; exactly constant curves dropped; a missing p counts as 1):
  AUC on -p (ties count half); sensitivity, specificity, accuracy with p < .05 called periodic.
Estimation metrics (periodic curves only; truth from the generator, which draws AMPLITUDE x cos(2 pi t / PERIOD - PHASE)):
  period MAE (hours);
  phase MAE (hours) = circular error of the peak time: true peak = (PHASE mod 2 pi) PERIOD / (2 pi), error =
    min(d, PERIOD - d) with d = |estimated - true| mod PERIOD; estimated peak: MetaCycle <METHOD>_adjphase (hours),
    BioCycle phase_hours = phase_radians x period / (2 pi) (new BioCycle: phase from the manuscript's cosine fit);
  normalized amplitude error = mean over periodic curves of |estimated - true amplitude| / true amplitude (relative,
    so curves and methods are comparable; true amplitudes range 1-100; the generator's amplitude multiplies the unit
    waveform, for a cosine the peak-to-mean height; the methods define amplitude somewhat differently).
  n_estimated = periodic curves with finite period, peak time and amplitude estimates.

Writes results/synthetic_comparison.tsv (one row per grid x test generator x condition x method),
results/synthetic_summary.tsv and results/synthetic_comparison.md (mean over the 8 grids and, per metric, the number
of grids where each method is best; 3 decimals, ties at 3 decimals are all best).
"""
import json

import numpy as np
import pandas as pd

import common as c

NEWCFG = json.load(open(c.METHODS / 'biocycle_new' / 'config.json'))
NEW = {'BioCycle new': NEWCFG['main_scheme']}  # method name -> scheme (models/<scheme>/): the configured main BC2 (2026-11-30: r005_s1)
assert set(NEW.values()) <= set(NEWCFG['schemes'])
METHODS = ['ARSER', 'JTK', 'LS', 'BC 2016 (own null)'] + list(NEW)
MC_NAME = {'ARS': 'ARSER', 'JTK': 'JTK', 'LS': 'LS'}
S16 = c.RESULTS / 'scores' / 'biocycle2016'


def truth(grid, gen):
    ids, _, raw, y = c.synthetic_set(grid, gen)
    lab = pd.read_csv(c.DATA / 'test_sets' / grid / f'{gen}.labels.tsv', sep='\t', dtype={'ID': str}).set_index('ID').loc[ids]
    per = lab.PERIOD.values.astype(float)
    peak = np.mod(lab.PHASE.values.astype(float), 2 * np.pi) * per / (2 * np.pi)
    # every trajectory is scored, including the constant (flat) aperiodic ones; a method that returns no P-value (NaN,
    # e.g. LS / JTK on a constant input) gets P = 1 in metrics() (user 2026-11-30; before, constants were dropped)
    keep = np.ones(len(y), dtype=bool)
    return ids, y, keep, per, peak, lab.AMPLITUDE.values.astype(float)


def metrics(y, keep, p, per_t, peak_t, amp_t, per, lag, amp):
    if np.isnan(p[keep]).all():  # no result on this design (uneven JTK shorter than the minimum period)
        yk = y[keep]
        return dict(n_pos=int(yk.sum()), n_neg=int((~yk).sum()), **{k: np.nan for k in (
            'auc', 'sensitivity', 'specificity', 'accuracy', 'n_estimated', 'period_mae', 'phase_mae_h', 'phase_err_frac',
            'amplitude_scale', 'amplitude_rel_err_raw', 'amplitude_rel_err')})
    p = np.where(np.isnan(p), 1.0, p)[keep]; yk = y[keep]; call = p < .05
    d = dict(n_pos=int(yk.sum()), n_neg=int((~yk).sum()), auc=c.auc(yk, -p), sensitivity=float(call[yk].mean()),
             specificity=float((~call[~yk]).mean()), accuracy=float((call == yk).mean()))
    pos = keep & y
    # each estimate on the periodic curves where the method gives a finite value for it
    okp, okl = pos & np.isfinite(per), pos & np.isfinite(lag)
    oka = pos & np.isfinite(amp) & (amp > 0)
    dd = np.mod(np.abs(lag[okl] - peak_t[okl]), per_t[okl])
    # amplitude: methods define amplitude differently (peak-to-mean, half peak-to-trough, ...), so each method's
    # estimates are first divided by its own scale = median(estimated / true) on this grid and test set; the error
    # is then |rescaled - true| / true
    scale = float(np.median(amp[oka] / amp_t[oka])) if oka.any() else np.nan
    d.update(n_estimated=int(okp.sum()), period_mae=float(np.mean(np.abs(per[okp] - per_t[okp]))) if okp.any() else np.nan,
             phase_mae_h=float(np.mean(np.minimum(dd, per_t[okl] - dd))) if okl.any() else np.nan,
             phase_err_frac=float(np.mean(np.minimum(dd, per_t[okl] - dd) / per_t[okl])) if okl.any() else np.nan,
             amplitude_scale=scale,
             amplitude_rel_err_raw=float(np.mean(np.abs(amp[oka] - amp_t[oka]) / amp_t[oka])) if oka.any() else np.nan,
             amplitude_rel_err=float(np.mean(np.abs(amp[oka] / scale - amp_t[oka]) / amp_t[oka])) if oka.any() else np.nan)
    return d


# metrics shown everywhere (3 decimals); True = higher is better
SHOW = [('auc', 'AUC', True), ('sensitivity', 'Sens', True), ('specificity', 'Spec', True), ('accuracy', 'Acc', True),
        ('period_mae', 'Period MAE (h)', False), ('phase_err_frac', 'Phase err. (frac. of cycle)', False),
        ('amplitude_rel_err', 'Amplitude rel. err. (rescaled)', False)]
BENCH = ['ARSER', 'JTK', 'LS', 'BC 2016 (own null)']  # the benchmark methods; every other method is a new BioCycle


def win_flags(methods, values, higher):
    """Per method: does it count as a 'win' on this grid? New BioCycle rows: its value (3 decimals) matches or beats
    every benchmark method that has a value. Benchmark rows: best of all methods (3-decimal ties count for all)."""
    r = np.round(np.asarray(values, dtype=float), 3)
    top = best(values, higher)
    br = [v for m, v in zip(methods, r) if m in BENCH and not np.isnan(v)]
    bb = (max(br) if higher else min(br)) if br else np.nan
    out = {}
    for i, (m, v) in enumerate(zip(methods, r)):
        if m in BENCH:
            out[m] = i in top
        else:
            out[m] = (not np.isnan(v)) and (np.isnan(bb) or (v >= bb if higher else v <= bb))
    return out
WINS_NOTE = ('in parentheses: number of grids where the method wins: a new BioCycle row matches or beats every benchmark '
             '(BC 2016, ARSER, JTK, LS); a benchmark row is best of all methods; 3 decimals, ties count')
TESTS = [('new', 'complete'), ('new', 'missing10'), ('uneven', 'complete'), ('uneven', 'missing10'),
         ('figure', 'complete'), ('figure', 'missing10')]  # 'figure': the grids of the figures (c.FIG_SYNTH_IDS, even + uneven)
GRIDS_OF = {'new': c.GRID_IDS, 'uneven': c.UNEVEN_IDS, 'figure': c.FIG_SYNTH_IDS}  # test_generator column: 'new' = 8 even grids, 'uneven' = uneven designs (same new generator)


def collect():
    """Per grid x test generator x condition x method: truth and the method's per-curve p, period, peak time, amplitude."""
    mc = pd.concat([pd.read_csv(c.RESULTS / 'metacycle' / f, sep='\t', dtype={'ID': str})
                    for f in ('heldout.tsv', 'heldout_uneven.tsv') if (c.RESULTS / 'metacycle' / f).exists()])
    out = []
    for grid in c.ALL_IDS:
        gset = 'new' if grid in c.GRID_IDS else 'uneven'  # test-set family: 'new' = 8 even grids, 'uneven' = uneven designs
        has16 = (S16 / f'{grid}__null_own.txt').exists() and (S16 / f'{grid}__heldout_new.estimates.tsv').exists()
        if not has16:
            print(f'WARNING {grid}: no BioCycle 2016 scores, left out', flush=True)
        own = np.loadtxt(S16 / f'{grid}__null_own.txt') if has16 else None
        bn = {m: np.load(c.RESULTS / 'scores' / 'biocycle_new' / s / f'{grid}.npz') for m, s in NEW.items()}
        for gen in (c.GENERATOR,):
            g = gen.split('_')[0]
            ids, y, keep, per_t, peak_t, amp_t = truth(grid, gen)
            t = dict(y=y, keep=keep, per_t=per_t, peak_t=peak_t, amp_t=amp_t)
            for cond in ('complete', 'missing10'):
                base = dict(grid=grid, test_generator=gset, condition=cond, truth=t)
                for m3, name in MC_NAME.items():
                    x = mc[(mc.grid == grid) & (mc.generator == gen) & (mc.condition == cond) & (mc.method == m3)]
                    if not x.empty:
                        x = x.set_index('ID').reindex(ids)
                        out.append(dict(base, method=name, p=x.p.values, per=x.period.values, lag=x.phase_h.values,
                                        amp=x.amplitude.values))
                if cond == 'complete' and has16:
                    e = pd.read_csv(S16 / f'{grid}__heldout_{g}.estimates.tsv', sep='\t')
                    out.append(dict(base, method='BC 2016 (own null)', p=c.pval(np.loadtxt(S16 / f'{grid}__heldout_{g}.txt'), own),
                                    per=e.period.values, lag=e.phase_hours.values, amp=e.amp.values))
                key = f'heldout_{g}' if cond == 'complete' else f'missing_{g}'
                for m, z in bn.items():
                    out.append(dict(base, method=m, p=z[f'p_{key}'], per=z[f'period_{key}'], lag=z[f'phase_hours_{key}'],
                                    amp=z[f'amp_{key}']))
    return out


def best(values, higher):
    """Indices of the best value(s) after rounding to 3 decimals (ties are all best)."""
    r = np.round(np.asarray(values, dtype=float), 3)
    if np.all(np.isnan(r)):
        return set()
    b = np.nanmax(r) if higher else np.nanmin(r)
    return {i for i, v in enumerate(r) if v == b}


def summary(r):
    """Per test x method: mean over grids of each metric, and in how many grids the method is best (3-decimal ties
    count for every tied method)."""
    rows = []
    for g, cond in TESTS:
        x = r[r.grid.isin(GRIDS_OF[g]) & (r.condition == cond)]  # 'new' / 'uneven' = the test_generator families
        methods = [m for m in METHODS if m in set(x.method)]
        wins = {(m, k): 0 for m in methods for k, _, _ in SHOW}
        for grid in GRIDS_OF[g]:
            gx = x[x.grid == grid].set_index('method').reindex(methods)
            for k, _, higher in SHOW:
                for m, w in win_flags(methods, gx[k].values, higher).items():
                    wins[m, k] += int(w)
        for m in methods:
            d = dict(test_generator=g, condition=cond, method=m, n_grids=int(x[x.method == m].auc.notna().sum()))
            for k, _, _ in SHOW:
                d[k] = float(x[x.method == m][k].mean()); d[k + '_wins'] = wins[m, k]
            rows.append(d)
    return pd.DataFrame(rows)


def main():
    rows = []
    for d in collect():
        t = d['truth']
        rows.append(dict(grid=d['grid'], test_generator=d['test_generator'], condition=d['condition'], method=d['method'],
                         **metrics(t['y'], t['keep'], d['p'], t['per_t'], t['peak_t'], t['amp_t'], d['per'], d['lag'], d['amp'])))
    r = pd.DataFrame(rows)
    r.to_csv(c.RESULTS / 'synthetic_comparison.tsv', sep='\t', index=False)
    s = summary(r)
    s.to_csv(c.RESULTS / 'synthetic_summary.tsv', sep='\t', index=False)
    md = ['# Synthetic comparison (held-out test sets: 8 even grids, and the uneven designs of data/grids_uneven.tsv)', '',
          'Generated by scripts/synthetic_comparison.py. Each cell: mean over the grids of the test set; ' + WINS_NOTE + '. The best '
          'mean is in bold. Sens/Spec/Acc at p < .05. Period MAE in hours; phase = peak-time error as a fraction of the '
          'true period (0 to 0.5); amplitude = |rescaled estimate - true| / true, each method rescaled by its median '
          'estimated/true ratio per grid (amplitude_rel_err_raw in the tsv is without rescaling); periodic curves only. '
          'Per-grid values: synthetic_comparison.tsv; figures: '
          'figures/synthetic_*.png.', '']
    for g, cond in TESTS:
        x = s[(s.test_generator == g) & (s.condition == cond)].reset_index(drop=True)
        tname = {'new': '8 even grids', 'uneven': f'{len(c.UNEVEN_IDS)} uneven designs', 'figure': f'the {len(GRIDS_OF[g])} grids / designs of the figures'}[g]
        md += [f'## Test set: {tname} (new generator), {"complete" if cond == "complete" else "10% of time points missing"}', '',
               '| Method | ' + ' | '.join(h for _, h, _ in SHOW) + ' |', '|---|' + '---|' * len(SHOW)]
        bests = {k: best(x[k].values, higher) for k, _, higher in SHOW}
        for i, row in x.iterrows():
            cells = []
            for k, _, _ in SHOW:
                v = f'{row[k]:.3f} ({row[k + "_wins"]} of {row.n_grids})'
                cells.append(f'**{v}**' if i in bests[k] else v)
            md.append(f'| {row.method} | ' + ' | '.join(cells) + ' |')
        md.append('')
    (c.RESULTS / 'synthetic_comparison.md').write_text('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
