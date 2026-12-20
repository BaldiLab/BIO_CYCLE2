#!/usr/bin/env python
"""Biological labels (Kousha's labels; 8 even grids and the uneven designs, complete and with time points removed): the new BioCycle with BioCycle.py's four ways of combining the
periodicity p-value with the replicate-scatter p-value, against BioCycle 2016, ARSER, JTK_CYCLE and Lomb-Scargle.

New BioCycle (flatten_pool networks trained on the new generator; the classifier gives p_alpha), as in BioCycle.py main():
  p_alpha   periodicity: the classifier score against the biological null (score_biocycle_new.py: p_labels)
  scatter   per gene: mean over time points of the replicate SD (population SD of the observed replicates) divided by
            the SD of the per-time-point means; 0 if both are 0, 6 if only the mean SD is 0 (trajectory.py)
  null      for each replicate layout (time points x number of replicate columns per time point; genes from different
            datasets have different layouts, BioCycle.py is run per dataset file): 100,000 simulated genes, time-point
            means ~ N(0, 1), replicates = mean + N(0, sigma_n); seed 1729 per layout (BioCycle.py does not seed).
            sigma_n = f(T, R) (methods/scatter_null/sigma_function.json; T time points, R mean replicates per time
            point): fitted per CircadiOmics sampling design to the null gamma of a core-clock two-gamma mixture of beta
            (scatter_null/, since 2026-11-28; before: 10,000 genes, sigma_n = 2.9 for every layout)
  p_beta    share of null scatters smaller than the gene's scatter (np.mean(x > null))
  combined  friston   max(p_alpha, p_beta)^2
            fisher    scipy.stats.combine_pvalues([p_alpha, p_beta], 'fisher')
            stouffer  scipy.stats.combine_pvalues([p_alpha, p_beta], 'stouffer')
            edgington s = p_alpha + p_beta; s^2 / 2, minus (s - 1)^2 if s > 1
  A layout with at most one replicate per time point uses p_alpha (BioCycle.py skips the combination).
Other methods: BioCycle 2016 (own synthetic null, replicate means), ARSER (replicate means), JTK and LS (all replicates).

Metrics per grid (genes labeled periodic / not periodic): AUC on -p (a missing p counts as 1), sensitivity,
specificity, accuracy at p < .05. Rounded to 3 decimals; methods tied at 3 decimals are all best.
Writes results/bio_comparison.tsv, results/bio_summary.tsv, results/bio_comparison.md and four figures:
results/figures/biological_labels{,_uneven,_missing10,_uneven_missing10}.png.
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import combine_pvalues  # noqa: E402

import common as c  # noqa: E402
import plot_synthetic as ps  # noqa: E402
import synthetic_comparison as sc  # noqa: E402

_CFG = json.load(open(c.METHODS / 'biocycle_new' / 'config.json'))
SCHEMES = {'BC new': _CFG['main_scheme']}  # method-name prefix -> scheme: the configured main BC2 (2026-11-30: r005_s1)
assert set(SCHEMES.values()) <= set(_CFG['schemes'])
COMBOS = ['friston', 'fisher', 'stouffer', 'edgington']
NULL_N, SEED = 100000, 1729
_SIGMA = json.load(open(c.METHODS / 'scatter_null' / 'sigma_function.json'))
SIGMA_FN, SIGMA_LIMITS = _SIGMA['coef'], _SIGMA['limits']


def null_sd(counts):
    """replicate noise sigma_n of the scatter null for a layout (tuple of replicate counts per time point).
    Two-step clamp (user 2026-12-04): T and R are clamped to the range of the fitted layouts, then sigma to the range
    of their fitted sigma (sigma_function.json 'limits'), so the formula is never extrapolated."""
    a, b, cc, d = SIGMA_FN; L = SIGMA_LIMITS
    T = np.log(np.clip(len(counts), *L['T'])); R = np.log(np.clip(np.mean(counts), *L['R']))
    return float(np.clip(np.exp(a + b * T + cc * R + d * T * R), *L['sigma']))
HUE = {'friston': '#2a78d6', 'fisher': '#1baf7a', 'stouffer': '#eda100', 'edgington': '#e34948'}
STYLE = {}
for k in COMBOS:
    STYLE[f'BC new {k.capitalize()}'] = (f'BC new · {k.capitalize()}', HUE[k], '-')
STYLE.update({'BC 2016 (own null)': ('BC 2016', '#008300', '-.'), 'ARSER': ('ARSER', '#52514e', (0, (6, 2, 1, 2, 1, 2))),
              'JTK': ('JTK', '#898781', (0, (1, 1.5))), 'LS': ('LS', '#0b0b0b', (0, (10, 3)))})
METHODS = list(STYLE)
SHOW = [('auc', 'AUC', True), ('sensitivity', 'Sens', True), ('specificity', 'Spec', True), ('accuracy', 'Acc', True)]
FIGCOLS = [('auc', 'AUC', True), ('accuracy', 'Accuracy at p = 0.05 cutoff', True)]  # figure tables (user 2026-11-24); tables / tsv keep SHOW


def scatter(groups):
    """BioCycle trajectory.py compute_statistics: groups = list of replicate arrays per time point (NaN = missing)."""
    obs = [g[~np.isnan(g)] for g in groups]
    if max(len(o) for o in obs) == 1:
        means, rep_sd = [o[0] for o in obs], 0.0
    else:
        means = [float(np.mean(o)) for o in obs]; rep_sd = float(np.mean([np.std(o) for o in obs]))
    mean_sd = float(np.std(means))
    if mean_sd == 0:
        return 0.0 if rep_sd == 0 else 6.0
    return rep_sd / mean_sd


def scatter_null(counts):
    """scatter null: means ~ N(0,1) per time point, replicates = mean + N(0, sigma_n(layout)), counts replicates per point."""
    rng = np.random.RandomState(SEED)
    sd = null_sd(counts)
    means = rng.normal(0, 1, size=(NULL_N, len(counts)))
    reps = [rng.normal(0, sd, size=(NULL_N, k)) + means[:, [t]] for t, k in enumerate(counts)]
    # vectorized scatter() (all replicates observed; at least one time point has > 1 replicate)
    rep_sd = np.mean(np.stack([r.std(axis=1) for r in reps], axis=1), axis=1)
    mean_sd = np.stack([r.mean(axis=1) for r in reps], axis=1).std(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(mean_sd == 0, np.where(rep_sd == 0, 0.0, 6.0), rep_sd / mean_sd)


def combine(pa, pb, how):
    if how == 'friston':
        return np.maximum(pa, pb) ** 2
    if how == 'edgington':
        s = pa + pb; p = s ** 2 / 2.0
        return np.where(s > 1, p - 2 * (s - 1) ** 2 / 2, p)
    with np.errstate(all='ignore'):
        return np.array([combine_pvalues([x, y], method=how)[1] for x, y in zip(pa, pb)])


TESTS = [('even', 'complete'), ('uneven', 'complete'), ('even', 'missing10'), ('uneven', 'missing10'),
         ('figure', 'complete'), ('figure', 'missing10')]  # 'figure': the grids of the figures (user 2026-11-23)
GRIDS_OF = {'even': c.GRID_IDS, 'uneven': c.UNEVEN_BIO_IDS,  # uneven: 0,2,4,8 h left out (no periodic label)
            'figure': c.FIG_BIO_IDS}  # figures: these even grids and uneven designs together (only these sets are plotted)
FIG = {('even', 'complete'): 'biological_labels.png', ('uneven', 'complete'): 'biological_labels_uneven.png',
       ('even', 'missing10'): 'biological_labels_missing10.png', ('uneven', 'missing10'): 'biological_labels_uneven_missing10.png',
       ('figure', 'complete'): 'biological_labels.png', ('figure', 'missing10'): 'biological_labels_missing10.png'}
TITLE = {('even', 'complete'): '8 even grids, complete', ('uneven', 'complete'): 'uneven sampling designs, complete',
         ('even', 'missing10'): '8 even grids, time points removed', ('uneven', 'missing10'): 'uneven sampling designs, time points removed',
         ('figure', 'complete'): 'complete', ('figure', 'missing10'): 'time points removed'}


def collect(gset, cond):
    """One record per grid x method: labels y and p-values. cond 'missing10' (since 2026-11-22): the balanced gap
    patterns of make_missing_patterns.py (per gene, ceil(0.1 n) whole time points removed per pattern, every time point
    removed equally often); p is then [genes, R] (one column per pattern) and every metric is computed on all gene x pattern pairs pooled.
    The new BioCycle gets the removed points as missing (mask 0) and the scatter p-value uses the remaining time points;
    JTK / LS get NA for every replicate of a removed time point; ARSER and BioCycle 2016 cannot take missing values and
    are left out. Uneven designs: ARSER is not run; JTK on the hourly grid; BioCycle 2016 uses a model trained per design."""
    reps = pd.read_csv(c.DATA / 'labels' / 'replicates.tsv', sep='\t', dtype={'item_id': str})
    ml = pd.read_csv(c.RESULTS / 'metacycle' / 'pvalues_labels.tsv', sep='\t', dtype={'item_id': str})
    ml = ml[ml.condition == cond]
    nulls, out, notes = {}, [], []
    for grid in GRIDS_OF[gset]:
        ids, lab, _ = c.labels_set(grid); ids = list(ids); n = len(c.TIMES[grid])
        if cond == 'missing10':
            pids, keepR = c.missing_patterns('labels', grid); assert list(pids) == ids
        else:
            keepR = np.ones((len(ids), 1, n), dtype=int)
        R = keepR.shape[1]
        g = reps[reps.grid == grid]
        pb, multi = np.zeros((len(ids), R)), np.zeros((len(ids), R), dtype=bool)
        by = {iid: d for iid, d in g.groupby('item_id')}
        for i, iid in enumerate(ids):
            d = by[iid]
            for r in range(R):
                groups = [d.value.values[d.time_hours.values == t].astype(float) for t, k in zip(c.TIMES[grid], keepR[i, r]) if k]
                counts = tuple(len(x) for x in groups); multi[i, r] = max(counts) > 1
                if multi[i, r]:
                    if counts not in nulls:
                        nulls[counts] = scatter_null(counts)
                    pb[i, r] = np.mean(scatter(groups) > nulls[counts])
        y = lab == 1; keep = lab >= 0
        rec = dict(grid=grid, y=y[keep])
        sq = (lambda a: a[:, 0]) if cond == 'complete' else (lambda a: a)  # complete: 1-D as before
        for gname, scheme in SCHEMES.items():
            z = np.load(c.RESULTS / 'scores' / 'biocycle_new' / scheme / f'{grid}.npz')
            pa = z['p_labels'][:, None] if cond == 'complete' else z['p_labels_missing_bal']
            assert pa.shape == (len(ids), R)
            const = z['const_labels'][:, None] if cond == 'complete' else z['const_labels_missing_bal']
            for k in COMBOS:
                p = np.where(multi, combine(pa.ravel(), pb.ravel(), k).reshape(pa.shape), pa)
                p = np.where(const, 1.0, p)  # BC2: constant mean trajectory -> P = 1 (user 2026-11-30)
                notes.append(dict(grid=grid, method=f'{gname} {k.capitalize()}', nan_p=int(np.isnan(p[keep]).sum())))
                out.append(dict(rec, method=f'{gname} {k.capitalize()}', p=sq(p[keep])))
        if cond == 'complete' and not (c.RESULTS / 'scores' / 'biocycle2016' / f'{grid}__labels.txt').exists():
            print(f'WARNING {grid}: no BioCycle 2016 scores, left out', flush=True)
        elif cond == 'complete':
            own = np.loadtxt(c.RESULTS / 'scores' / 'biocycle2016' / f'{grid}__null_own.txt')
            out.append(dict(rec, method='BC 2016 (own null)', p=c.pval(np.loadtxt(c.RESULTS / 'scores' / 'biocycle2016' / f'{grid}__labels.txt'), own)[keep]))
        m = ml[ml.grid == grid]
        mc = [('averaged', 'ARS', 'ARSER'), ('replicates', 'JTK', 'JTK'), ('replicates', 'LS', 'LS')]
        if cond != 'complete':
            mc = mc[1:]
        if grid in c.UNEVEN_IDS:  # ARS is not run on uneven designs; JTK runs on the hourly grid (run_metacycle.hourly)
            mc = [x for x in mc if x[1] != 'ARS']
        for inp, m3, name in mc:
            x = m[(m.input == inp) & (m.method == m3)]
            if cond == 'complete':
                v = x.set_index('item_id').p.reindex(ids).values[:, None]
            else:
                v = np.stack([x[x.pattern == r].set_index('item_id').p.reindex(ids).values for r in range(R)], axis=1)
            assert np.isfinite(v).sum() > 0 or (grid in c.UNEVEN_IDS and m3 == 'JTK'), (grid, cond, name)  # uneven JTK may give no result
            out.append(dict(rec, method=name, p=sq(v[keep])))
        print(f'{gset} {cond} {grid}: {keep.sum()} labeled genes, {R} gap pattern(s)', flush=True)
    return out, pd.DataFrame(notes)


def metrics(y, p):
    """p: [genes] or [genes, R] (gap patterns). With patterns, every gene x pattern pair is counted once and each metric
    is computed once on all pairs together (pooled; since 2026-11-27, user decision; before: mean of per-pattern
    metrics). Accuracy, sensitivity and specificity are the same either way; AUC differs by about .001 at most."""
    npos, nneg = int(y.sum()), int((~y).sum())  # genes (not gene x pattern pairs)
    if p.ndim == 2:
        y = np.repeat(y[:, None], p.shape[1], axis=1).ravel(); p = p.ravel()
    if np.isnan(p).all():  # the method gave no result on this design (uneven JTK shorter than the minimum period)
        return dict(n_pos=npos, n_neg=nneg, auc=np.nan, sensitivity=np.nan, specificity=np.nan, accuracy=np.nan)
    p = np.where(np.isnan(p), 1.0, p); call = p < .05
    return dict(n_pos=npos, n_neg=nneg, auc=c.auc(y, -p), sensitivity=float(call[y].mean()),
                specificity=float((~call[~y]).mean()), accuracy=float((call == y).mean()))


def main():
    allr, alls, md = [], [], ["# Biological labels: new BioCycle p-value combinations vs other methods", '',
                              "Kousha's labels. Each cell: mean over the grids (designs) of the test; " + sc.WINS_NOTE +
                              '. Best mean in bold. Sens / Spec / Acc at p < .05. Time points removed: balanced gap '
                              'patterns, ceil(0.1 n) whole time points per pattern, every time point removed equally often, metrics computed on all gene x pattern pairs pooled. Per grid: bio_comparison.tsv; figures: '
                              'figures/biological_labels*.png.', '']
    for gset, cond in TESTS:
        data, notes = collect(gset, cond)
        r = pd.DataFrame([dict(grid=d['grid'], method=d['method'], **metrics(d['y'], d['p'])) for d in data])
        r = r.merge(notes, how='left', on=['grid', 'method'])
        grids = GRIDS_OF[gset]
        b = r.groupby('method').size()  # every method exactly once per grid; a method missing on some grid is left out
        assert (b <= len(grids)).all()
        if gset == 'figure':  # even + uneven together: ARSER (not run on uneven sampling) is kept, shown as - there
            b = b.clip(upper=0) + len(grids)
        for m in b.index[b < len(grids)]:
            print(f'WARNING {gset} {cond}: {m} missing on {len(grids) - b[m]} grids, left out of this test', flush=True)
        r = r[r.method.isin(b.index[b == len(grids)])]; data = [d for d in data if d['method'] in set(r.method)]
        methods = [m for m in METHODS if m in set(r.method)]
        if gset == 'figure':  # user 2026-11-24: every method in every table; not run on a grid / test -> NA
            methods = list(METHODS)
        wins = {(m, k): 0 for m in methods for k, _, _ in SHOW}
        for grid in grids:
            gx = r[r.grid == grid].set_index('method').reindex(methods)
            for k, _, hi in SHOW:
                for m, w in sc.win_flags(methods, gx[k].values, hi).items():
                    wins[m, k] += int(w)
        srows = []
        for m in methods:
            d = dict(grid_set=gset, condition=cond, method=m, n_grids=int(r[r.method == m].auc.notna().sum()))
            for k, _, _ in SHOW:
                d[k] = float(r[r.method == m][k].mean()); d[k + '_wins'] = wins[m, k]
            srows.append(d)
        s = pd.DataFrame(srows)
        n = int(r[r.method == methods[0]].n_pos.sum() + r[r.method == methods[0]].n_neg.sum())
        md += [f'## {TITLE[gset, cond]} ({len(grids)} {"grids" if gset == "even" else "designs"}, {n} genes)', '',
               '| Method | ' + ' | '.join(h for _, h, _ in SHOW) + ' |', '|---|' + '---|' * len(SHOW)]
        bests = {k: sc.best(s[k].values, hi) for k, _, hi in SHOW}
        for i, row in s.iterrows():
            cells = [f'{row[k]:.3f} ({row[k + "_wins"]} of {row.n_grids})' for k, _, _ in SHOW]
            md.append(f'| {row.method} | ' + ' | '.join(f'**{v}**' if i in bests[k] else v for v, (k, _, _) in zip(cells, SHOW)) + ' |')
        md += ['', f'Combined p-values that came out undefined (NaN, counted as p = 1): {int(r.nan_p.fillna(0).sum())}.', '']
        allr.append(r.assign(grid_set=gset, condition=cond)); alls.append(s)
        if gset == 'figure':  # user 2026-11-23: only the combined figures
            plot(r, s, data, gset, cond, methods)
    pd.concat(allr).to_csv(c.RESULTS / 'bio_comparison.tsv', sep='\t', index=False)
    pd.concat(alls).to_csv(c.RESULTS / 'bio_summary.tsv', sep='\t', index=False)
    (c.RESULTS / 'bio_comparison.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


def plot(r, s, data, gset, cond, methods):
    INK, INK2, MUTED, RULE, SURFACE = ps.INK, ps.INK2, ps.MUTED, ps.RULE, ps.SURFACE
    grids = GRIDS_OF[gset]; nrow = int(np.ceil(len(grids) / 4))
    tab = 2.3 * (len(methods) + 1) / 13; summ = 3.4 * (len(methods) + 1) / 13
    ratios = [2.75, tab] * nrow + [summ]
    fig = plt.figure(figsize=(26, 3.6 + 21.4 * sum(ratios) / 13.5), facecolor=SURFACE)
    fh = fig.get_figheight(); y_of = lambda inch: 1 - inch / fh
    gs = fig.add_gridspec(2 * nrow + 1, 4, height_ratios=ratios, hspace=0.3, wspace=0.12,
                          left=0.03, right=0.985, top=y_of(2.1), bottom=0.015)
    fig.suptitle('Biological data' + ('' if cond == 'complete' else ', missing time points'),
                 x=0.03, ha='left', fontsize=20, fontweight='bold', color=INK, y=y_of(0.45))
    fig.text(0.03, y_of(0.95), 'New BioCycle (4 p-value combination methods) vs benchmark methods', fontsize=13, fontweight='bold', color=INK2, va='top')
    handles = [Line2D([], [], color=STYLE[m][1], ls=STYLE[m][2], lw=2, label=STYLE[m][0]) for m in methods]
    fig.legend(handles=handles, loc='upper left', ncol=8, frameon=False, fontsize=10.5,
               bbox_to_anchor=(0.025, y_of(1.35)), handlelength=3.2, columnspacing=2.0)
    idx = {(d['grid'], d['method']): d for d in data}
    for gi, grid in enumerate(grids):
        rr, cc = 2 * (gi // 4), gi % 4
        sub = gs[rr, cc].subgridspec(1, 2, wspace=0.32)
        ax, axa = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
        gx = r[r.grid == grid].set_index('method').reindex(methods)
        ax.plot([0, 1], [0, 1], color=RULE, lw=1, zorder=0)
        axa.axvline(0.05, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0)
        axa.text(0.05, 0.215, ' p = .05', color=MUTED, fontsize=7.5, va='bottom')
        for m in reversed(methods):
            d = idx.get((grid, m))
            if d is None:
                continue  # not run on this design (ARSER on uneven sampling)
            y = d['y']
            if np.isnan(d['p']).all():
                continue  # no result on this design
            p = np.where(np.isnan(d['p']), 1.0, d['p'])
            if p.ndim == 2:  # gap patterns: curves of all patterns pooled (tables: mean over patterns)
                y = np.repeat(y, p.shape[1]); p = p.ravel()
            fpr, tpr = ps.roc(y, p)
            ax.plot(fpr, tpr, color=STYLE[m][1], ls=STYLE[m][2], lw=1.5, label=f'{STYLE[m][0]}  {gx.loc[m, "auc"]:.3f}')
            axa.plot(ps.CUTS, [np.mean((p < u) == y) for u in ps.CUTS], color=STYLE[m][1], ls=STYLE[m][2], lw=1.5)
        h, l = ax.get_legend_handles_labels()
        leg = ax.legend(h[::-1], l[::-1], title='AUC', loc='lower right', fontsize=6, title_fontsize=6.5, frameon=True,
                        handlelength=2.0, borderpad=0.3, labelspacing=0.15)
        leg.get_frame().set_edgecolor(RULE); leg.get_frame().set_facecolor(SURFACE)
        npos, nneg = int(gx.iloc[0].n_pos), int(gx.iloc[0].n_neg)
        ax.set_title(ps.times_title(grid), loc='left', fontsize=11, fontweight='bold', color=INK, pad=16)
        ax.text(0, 1.015, f'n = {npos + nneg:,}', transform=ax.transAxes, fontsize=9.5, color=INK2)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.005); ax.set_aspect('equal')
        ax.set_xlabel('False-positive rate', fontsize=8.5); ax.set_ylabel('True-positive rate', fontsize=8.5)
        axa.set_xlim(0, 1); axa.set_ylim(0.2, 1.0); axa.set_box_aspect(1); axa.set_xticks(np.arange(0, 1.01, 0.2))
        axa.set_xlabel('p-value cutoff (periodic if p < cutoff)', fontsize=8.5); axa.set_ylabel('Accuracy', fontsize=8.5)
        for a in (ax, axa):
            a.set_facecolor(SURFACE); a.tick_params(labelsize=7.5); a.grid(color=RULE, lw=0.4, alpha=0.6)
            for sp in ('top', 'right'):
                a.spines[sp].set_visible(False)
        bold = {(i, j) for j, (k, _, hi) in enumerate(FIGCOLS) for i in sc.best(gx[k].values, hi)}
        rows = [[STYLE[m][0]] + ['NA' if pd.isna(gx.loc[m, k]) else f'{gx.loc[m, k]:.3f}' for k, _, _ in FIGCOLS] for m in methods]
        ps.table(fig.add_subplot(gs[rr + 1, cc]), rows, [h for _, h, _ in FIGCOLS], bold, fontsize=8, first_width=0.36)
    sx = s.set_index('method').reindex(methods)
    axs = fig.add_subplot(gs[2 * nrow, :])
    bold = {(i, j) for j, (k, _, hi) in enumerate(FIGCOLS) for i in sc.best(sx[k].values, hi)}
    rows = [[STYLE[m][0]] + ['NA' if pd.isna(sx.loc[m, k]) else f'{sx.loc[m, k]:.3f}' for k, _, _ in FIGCOLS] for m in methods]
    ps.table(axs, rows, [h for _, h, _ in FIGCOLS], bold, fontsize=10.5, first_width=0.2)
    axs.set_title(f'Mean over the {len(grids)} grids', loc='left', fontsize=12.5, fontweight='bold', color=INK)
    out = c.RESULTS / 'figures' / FIG[gset, cond]
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, facecolor=SURFACE); plt.close(fig)
    print('wrote', out, flush=True)


if __name__ == '__main__':
    main()
