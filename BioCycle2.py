#!/usr/bin/env python
"""Run BIO_CYCLE.2 on an expression table.

    python BioCycle2.py --input_file example/example_input_file.tsv --output_dir results/
"""
import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["BC_ALPHA_NULL"] = str(ROOT / "alpha_null_v2" / "data" / "bio_hourly_r005_s1.npy")
sys.path.insert(0, str(ROOT / "benchmark" / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import common as c  # noqa: E402
import bio_comparison as bc  # noqa: E402
import score_biocycle_new as sbn  # noqa: E402

MODEL_DIRS = [ROOT / "benchmark" / "methods" / "biocycle_new" / "models" / "r005_s1",
              ROOT / "recipe_test" / "models" / "R005" / "seed1"]


def read_table(fname):
    """IDs, sampling times and one [genes, replicates] array per time (NaN = missing). The first number in a column
    name is its sampling time."""
    # header=None: pandas would rename repeated column names (0, 0 -> 0, 0.1), which changes their sampling times
    df = pd.read_csv(fname, sep="\t", header=None, dtype=str, keep_default_na=False)
    names, df = df.iloc[0], df.iloc[1:]
    found = [re.search(r"^[^0-9]*([0-9]+(\.[0-9]+)?)", name) for name in names[1:]]
    if not all(found):
        sys.exit("Every column after the first needs a sampling time in its name, e.g. ZT4_REP1")
    column_times = np.array([float(m.group(1)) for m in found])
    values = np.array(df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce"), dtype=np.float64)
    values[~np.isfinite(values)] = np.nan
    times = np.unique(column_times)
    return df.iloc[:, 0].values, times, [values[:, column_times == t] for t in times]


def load_networks(times):
    design = [t - times[0] for t in times]
    for name, design_times in c.TIMES.items():
        if len(design_times) == len(design) and np.allclose(design_times, design):
            for folder in MODEL_DIRS:
                if (folder / (name + ".pt")).exists() and (folder / (name + ".period.pt")).exists():
                    nets = []
                    for cls, f in ((sbn.FlattenPoolClassifier, ".pt"), (sbn.FlattenPoolPeriod, ".period.pt")):
                        net = cls(len(design))
                        net.load_state_dict(torch.load(folder / (name + f), map_location="cpu", weights_only=True))
                        nets.append(net.eval())
                    return name, nets
    sys.exit("There are no networks for the sampling times %s h. See 'Other sampling designs' in README.md."
             % ", ".join("%g" % t for t in times))


def q_values(p):
    """Benjamini-Hochberg."""
    order = np.argsort(p)
    ranked = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    q = np.empty(len(p))
    q[order] = np.minimum(ranked, 1)
    return q


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_file", required=True, help="Tab-separated input table")
    parser.add_argument("--output_dir", required=True, help="Directory for results.tsv")
    parser.add_argument("--pval_comb", default="edgington", choices=["edgington", "fisher", "stouffer", "friston"],
                        help="P-value combination method")
    args = parser.parse_args()

    ids, times, reps = read_table(args.input_file)
    name, (periodicity_net, period_net) = load_networks(times)
    counts = np.stack([np.isfinite(r).sum(axis=1) for r in reps], axis=1)
    use = (counts > 0).sum(axis=1) >= 2  # rows with fewer observed time points get NA
    all_ids, ids, counts, reps = ids, ids[use], counts[use], [r[use] for r in reps]
    if len(ids) == 0:
        sys.exit("No row has values at two or more sampling times")
    keep = (counts > 0).astype(int)
    means = np.stack([np.nansum(r, axis=1) for r in reps], axis=1) / np.maximum(counts, 1)
    print("%d rows, %d sampling times (%s)" % (len(all_ids), len(times), name), flush=True)

    # periodicity score and P-value
    inputs = sbn.prepare(means, keep)
    alpha = sbn.forward(periodicity_net, inputs)[:, 0].astype(np.float64)
    null = sbn.forward(periodicity_net, sbn.prepare(c.bio_null(name)))[:, 0].astype(np.float64)
    p = c.pval(alpha, null)

    # replicate variability score and P-value, for rows with replicates
    beta, nulls = np.full(len(ids), np.nan), {}
    p_beta, has_reps = np.zeros(len(ids)), counts.max(axis=1) > 1
    for i in np.where(has_reps)[0]:
        layout = tuple(int(k) for k in counts[i] if k)
        if layout not in nulls:
            nulls[layout] = np.sort(bc.scatter_null(layout))
        beta[i] = bc.scatter([r[i] for r, k in zip(reps, counts[i]) if k])
        p_beta[i] = np.searchsorted(nulls[layout], beta[i], side="left") / len(nulls[layout])
    p[has_reps] = bc.combine(p[has_reps], p_beta[has_reps], args.pval_comb)
    p = np.where(sbn.constant_rows(means, keep), 1.0, p)

    # period, phase, amplitude and offset
    period = np.clip(sbn.forward(period_net, inputs).astype(np.float64), sbn.LO, sbn.HI)
    phase = sbn.cosine_fit_phase(means, times, period, keep)
    amplitude = sbn.amplitudes(means, times, period, phase, keep)
    fitted = amplitude[:, None] * np.cos(2 * np.pi * times[None, :] / period[:, None] - phase[:, None])
    offset = np.nanmedian(np.where(keep == 1, means - fitted, np.nan), axis=1)

    results = pd.DataFrame({"ID": all_ids})
    for column, values in (("P_VALUE", p), ("Q_VALUE", q_values(p)), ("PERIOD", period),
                           ("LAG", phase * period / (2 * np.pi)), ("AMPLITUDE", amplitude), ("OFFSET", offset),
                           ("MEAN_PERIODICITY", alpha), ("SCATTER", beta)):
        results[column] = np.nan
        results.loc[use, column] = values
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "results.tsv", sep="\t", index=False, na_rep="NA")
    print("Wrote %s" % (out / "results.tsv"))


if __name__ == "__main__":
    main()
