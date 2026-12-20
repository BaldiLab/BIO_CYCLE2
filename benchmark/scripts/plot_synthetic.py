#!/usr/bin/env python
"""One PNG per synthetic test (new generator held-out test set: complete / 10% of time points missing):
  - per grid: ROC curves of all methods (AUC on -p, in the legend), accuracy as a function of the p-value cutoff
    (periodic if p < cutoff; cutoffs 0, 0.05, ..., 1; dashed line at .05), and a table of every metric for that grid
    (AUC, sensitivity, specificity, accuracy at p < .05; period MAE and phase (peak-time) MAE in hours; amplitude relative error);
  - a summary table: mean over the 8 grids and the number of grids where each method is best.
All values rounded to 3 decimals; the best value(s) at 3 decimals are bold (ties: all tied methods are best).
Uses the same numbers as synthetic_comparison.py (run that first). Writes results/figures/synthetic_<gen>_<cond>.png.

Colors: one hue per method (validated palette, light mode); every method also has its own line style.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import textwrap  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import common as c  # noqa: E402
import synthetic_comparison as sc  # noqa: E402

SURFACE, INK, INK2, MUTED, RULE = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#c3c2b7'
STYLE = {  # method: (short name, color, line style)
    'BioCycle new': ('BC new', '#2a78d6', '-'),
    'BC 2016 (own null)': ('BC 2016', '#008300', '-.'),
    'ARSER': ('ARSER', '#eda100', (0, (6, 2, 1, 2, 1, 2))),
    'JTK': ('JTK', '#1baf7a', (0, (1, 1.5))),
    'LS': ('LS', '#e34948', (0, (10, 3))),
}
ORDER = ['BioCycle new', 'BC 2016 (own null)', 'ARSER', 'JTK', 'LS']
COLS = [('auc', 'AUC'), ('accuracy', 'Accuracy at\np = 0.05 cutoff'),  # figure tables (user 2026-11-24: no Sens / Spec)
        ('period_mae', 'Period\nMAE (h)'), ('phase_err_frac', 'Phase MAE\n(fraction of period)'), ('amplitude_rel_err', 'Amplitude mean\n|est. - true| / true')]
HIGHER = {k: h for k, _, h in sc.SHOW}
CUTS = np.round(np.arange(0, 1.0001, 0.05), 2)  # p-value cutoffs for the accuracy curves: 0, 0.05, ..., 1
TITLE = {('new', 'complete'): 'New (Python) generator test set, 8 even grids, complete',
         ('new', 'missing10'): 'New (Python) generator test set, 8 even grids, 10% of time points missing',
         ('uneven', 'complete'): 'New (Python) generator test set, uneven sampling designs, complete',
         ('uneven', 'missing10'): 'New (Python) generator test set, uneven sampling designs, 10% of time points missing',
         ('figure', 'complete'): 'New (Python) generator test set, complete',
         ('figure', 'missing10'): 'New (Python) generator test set, 10% of time points missing'}
NOTE = {'uneven': ' Uneven designs: ARSER is not run (meta2d refuses it on uneven sampling); JTK is run on the hourly grid with the '
                  'unsampled hours as missing values (no value invented) and gives no result on 0,2,4,8 h and 0,6,7,8,11 h (shorter than the 20 h minimum '
                  'period; shown as –); BioCycle 2016 was trained for each design with its own code.',
        'figure': ' Uneven designs (u…): ARSER is not run (meta2d refuses it on uneven sampling; shown as –); JTK is run on the hourly grid '
                  'with the unsampled hours as missing values (identical to JTK on the real time points); BioCycle 2016 and the new BioCycle '
                  'were trained for each design. u6b_0-24 and u9_0-43 are synthetic only (no labeled data).'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': INK, 'axes.labelcolor': INK2,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': RULE})


def roc(y, p):
    s = -np.where(np.isnan(p), 1.0, p)
    o = np.argsort(-s, kind='mergesort'); s, yy = s[o], y[o]
    idx = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tps = np.cumsum(yy)[idx]; fps = idx + 1 - tps
    return np.r_[0, fps / (~y).sum()], np.r_[0, tps / y.sum()]


def table(ax, rows, header, bold, fontsize=8, first_width=0.3, widths=None):
    """rows: list of [method label, cell texts...]; bold: set of (row, metric column) to bold (0-based, labels excluded).
    The method label is an ordinary first column of fixed width, so it is never cut off."""
    ax.axis('off')
    n = len(header)
    t = ax.table(cellText=rows, colLabels=['Method'] + list(header), loc='upper center', cellLoc='center',
                 colWidths=[first_width] + (list(widths) if widths else [(1 - first_width) / n] * n), bbox=[0, 0, 1, 1])
    t.auto_set_font_size(False); t.set_fontsize(fontsize)
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor(RULE); cell.set_linewidth(0.5); cell.set_facecolor(SURFACE)
        if i == 0:
            cell.set_text_props(color=INK2, weight='bold')
        elif j == 0:
            cell.set_text_props(color=INK, ha='left'); cell.PAD = 0.03
        else:
            cell.set_text_props(color=INK, weight='bold' if (i - 1, j - 1) in bold else 'normal')


def times_title(grid):
    """Panel title: the grid's sampling times (hours from the first sample)."""
    return ', '.join(f'{t:g}' for t in c.TIMES[grid]) + ' h'


def FAM(grid):
    return 'new' if grid in c.GRID_IDS else 'uneven'  # test_generator family of a grid


def figure(r, s, data, g, cond):
    x = r[r.grid.isin(sc.GRIDS_OF[g]) & (r.condition == cond)]
    methods = list(ORDER) if g == 'figure' else [m for m in ORDER if m in set(x.method)]  # figure: every method, NA where not run
    grids = sc.GRIDS_OF[g]; nrow = int(np.ceil(len(grids) / 4))
    tab = 1.7 * (len(methods) + 1) / 6; summ = 2.6 * (len(methods) + 1) / 6
    ratios = [2.75, tab] * nrow + [summ]
    fig = plt.figure(figsize=(26, 3.3 + 16.2 * sum(ratios) / 11.5), facecolor=SURFACE)
    top = 1 - 2.1 / fig.get_figheight()
    gs = fig.add_gridspec(2 * nrow + 1, 4, height_ratios=ratios, hspace=0.3, wspace=0.12,
                          left=0.03, right=0.985, top=top, bottom=0.02)
    fh = fig.get_figheight(); y_of = lambda inch: 1 - inch / fh  # place the header in inches from the top
    fig.suptitle('Synthetic data' + ('' if cond == 'complete' else ', missing time points'), x=0.03, ha='left', fontsize=20,
                 fontweight='bold', color=INK, y=y_of(0.45))
    fig.text(0.03, y_of(0.95), 'New BioCycle (no p-value combination: the generator gives a single replicate per time point) vs benchmark methods', fontsize=13, fontweight='bold', color=INK2, va='top')
    handles = [Line2D([], [], color=STYLE[m][1], ls=STYLE[m][2], lw=2, label=STYLE[m][0]) for m in methods]
    fig.legend(handles=handles, loc='upper left', ncol=len(methods), frameon=False, fontsize=11,
               bbox_to_anchor=(0.025, y_of(1.35)), handlelength=3.2, columnspacing=2.2)
    for gi, grid in enumerate(grids):
        rr, cc = 2 * (gi // 4), gi % 4
        sub = gs[rr, cc].subgridspec(1, 2, wspace=0.32)
        ax, axa = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
        gx = x[x.grid == grid].set_index('method').reindex(methods)
        ax.plot([0, 1], [0, 1], color=RULE, lw=1, zorder=0)
        axa.axvline(0.05, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0)
        axa.text(0.05, 0.415, ' p = .05', color=MUTED, fontsize=7.5, va='bottom')
        for m in reversed(methods):  # new BioCycle drawn last (on top)
            d = data.get((grid, FAM(grid), cond, m))
            if d is None:
                continue  # method not run on this design (ARSER on uneven sampling)
            t = d['truth']; keep = t['keep']
            if np.isnan(d['p'][keep]).all():
                continue  # no result on this design
            yk, pk = t['y'][keep], np.where(np.isnan(d['p']), 1.0, d['p'])[keep]
            fpr, tpr = roc(yk, pk)
            ax.plot(fpr, tpr, color=STYLE[m][1], ls=STYLE[m][2], lw=1.8, label=f'{STYLE[m][0]}  {gx.loc[m, "auc"]:.3f}')
            axa.plot(CUTS, [np.mean((pk < u) == yk) for u in CUTS], color=STYLE[m][1], ls=STYLE[m][2], lw=1.8)
        h, l = ax.get_legend_handles_labels()
        leg = ax.legend(h[::-1], l[::-1], title='AUC', loc='lower right', fontsize=7, title_fontsize=7,
                        frameon=True, handlelength=2.2, borderpad=0.3, labelspacing=0.25)
        leg.get_frame().set_edgecolor(RULE); leg.get_frame().set_facecolor(SURFACE)
        t0 = next(data[k]['truth'] for k in data if k[0] == grid and k[2] == cond); npos = int((t0['keep'] & t0['y']).sum()); nneg = int((t0['keep'] & ~t0['y']).sum())
        ax.set_title(times_title(grid), loc='left', fontsize=11.5, fontweight='bold', color=INK, pad=16)
        ax.text(0, 1.015, f'n = {npos + nneg:,}', transform=ax.transAxes, fontsize=9.5, color=INK2)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.005); ax.set_aspect('equal')
        ax.set_xlabel('False-positive rate', fontsize=8.5); ax.set_ylabel('True-positive rate', fontsize=8.5)
        axa.set_xlim(0, 1); axa.set_ylim(0.4, 1.0); axa.set_box_aspect(1); axa.set_xticks(np.arange(0, 1.01, 0.2))
        axa.set_xlabel('p-value cutoff (periodic if p < cutoff)', fontsize=8.5); axa.set_ylabel('Accuracy', fontsize=8.5)
        for a in (ax, axa):
            a.set_facecolor(SURFACE); a.tick_params(labelsize=7.5); a.grid(color=RULE, lw=0.4, alpha=0.6)
            for sp in ('top', 'right'):
                a.spines[sp].set_visible(False)
        bold = {(i, j) for j, (k, _) in enumerate(COLS) for i in sc.best(gx[k].values, HIGHER[k])}
        rows = [[STYLE[m][0]] + ['NA' if pd.isna(gx.loc[m, k]) else f'{gx.loc[m, k]:.3f}' for k, _ in COLS] for m in methods]
        wide = [{'auc': 0.8, 'accuracy': 1.7, 'period_mae': 1.15, 'phase_err_frac': 2.1, 'amplitude_rel_err': 2.0}.get(k, 1.0) for k, _ in COLS]  # room for the long headers
        table(fig.add_subplot(gs[rr + 1, cc]), rows, [h for _, h in COLS], bold, first_width=0.15,
              widths=[0.85 * w / sum(wide) for w in wide])
    # summary over grids
    sx = s[(s.test_generator == g) & (s.condition == cond)].set_index('method').reindex(methods)
    axs = fig.add_subplot(gs[2 * nrow, :])
    bold = {(i, j) for j, (k, _) in enumerate(COLS) for i in sc.best(sx[k].values, HIGHER[k])}
    rows = [[STYLE[m][0]] + ['NA' if pd.isna(sx.loc[m, k]) else f'{sx.loc[m, k]:.3f}' for k, _ in COLS] for m in methods]
    table(axs, rows, [h.replace('\n', ' ') for _, h in COLS], bold, fontsize=11, first_width=0.12)
    axs.set_title(f'Mean over the {len(grids)} grids', loc='left', fontsize=12.5, fontweight='bold', color=INK)
    out = c.RESULTS / 'figures' / (f'synthetic_{cond}.png' if g == 'figure' else f'synthetic_{g}_{cond}.png')
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, facecolor=SURFACE)
    plt.close(fig)
    print('wrote', out, flush=True)


def main():
    r = pd.read_csv(c.RESULTS / 'synthetic_comparison.tsv', sep='\t')
    s = pd.read_csv(c.RESULTS / 'synthetic_summary.tsv', sep='\t')
    data = {(d['grid'], d['test_generator'], d['condition'], d['method']): d for d in sc.collect()}
    for g, cond in sc.TESTS:
        if g == 'figure':  # user 2026-11-23: one figure per test, grids c.FIG_SYNTH_IDS
            figure(r, s, data, g, cond)


if __name__ == '__main__':
    main()
