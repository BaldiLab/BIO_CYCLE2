# BIO_CYCLE.2

BIO_CYCLE.2 is a deep learning-based method for detecting rhythmicity in biological time-series data, such as circadian transcriptomic, proteomic, and metabolomic experiments. It tests whether each gene or feature is rhythmic and estimates its period, phase, amplitude, and offset. It is the successor of [BIO_CYCLE](https://github.com/BaldiLab/BIO_CYCLE).

**What is new**

- Transformer networks for periodicity detection and period estimation
- P-values that account for the variability among biological replicates
- Null distribution of the periodicity score built from biological data
- Support for completely missing time points
- Even and uneven sampling designs

---

## Installation

```bash
git clone https://github.com/BaldiLab/BIO_CYCLE2.git
cd BIO_CYCLE2
pip install -r requirements.txt
```

The trained networks are included. A GPU is only needed to train networks for new sampling designs.

---

## Usage

```bash
python BioCycle2.py --input_file example/example_input_file.tsv --output_dir results/
```

| Argument | Default | Description |
|---|---|---|
| `--input_file` | *(required)* | Path to the input `.tsv` file |
| `--output_dir` | *(required)* | Directory for the output `results.tsv` |
| `--pval_comb` | `edgington` | P-value combination method (`edgington`, `fisher`, `stouffer`, `friston`) |

### Input format

A tab-separated file with one gene or feature per row and one sample per column. The first number in each column name is the sampling time in hours; columns with the same time are replicates. Leave missing values empty or write `NA`.

| ID | ZT0_REP1 | ZT0_REP2 | ZT4_REP1 | ZT4_REP2 | ... |
|---|---|---|---|---|---|
| Per2 | 2.71 | 2.69 | 2.78 | 2.81 | ... |
| Dbp | 3.02 | 2.97 | 3.25 | NA | ... |

### Output

| Column | Description |
|---|---|
| `ID` | Gene / feature name |
| `P_VALUE` | P-value for rhythmicity |
| `Q_VALUE` | BH-adjusted q-value |
| `PERIOD` | Estimated period in hours (20 to 28) |
| `LAG` | Estimated phase: time of the peak, in hours |
| `AMPLITUDE` | Estimated amplitude |
| `OFFSET` | Estimated baseline level |
| `MEAN_PERIODICITY` | Periodicity score from the network (0 to 1) |
| `SCATTER` | Replicate variability score (`NA` without replicates) |

---

## How it works

1. **Periodicity.** A transformer network scores the mean trajectory of each gene. The score is compared with a null distribution built from biological data.
2. **Replicate variability.** The variability among replicates, relative to the variation over time, is compared with a simulated null distribution.
3. **P-value.** The two P-values are combined with Edgington's method.
4. **Parameters.** A second network estimates the period, which is then used to calculate the phase, amplitude, and offset.

<p align="center">
  <img src="docs/architecture.png" width="420" alt="Network architecture">
</p>

<p align="center"><em>Architecture of the two networks. Each time point is given as its standardized value x and an indicator m of whether it was observed.</em></p>

---

## Results

Mean over 11 sampling designs of manually labeled biological data and 12 designs of synthetic data, with complete time points. Best values are in bold.

| | ARSER | Lomb-Scargle | JTK_CYCLE | BIO_CYCLE | BIO_CYCLE.2 |
|---|---|---|---|---|---|
| AUC, biological data | 0.878 | 0.977 | 0.953 | 0.944 | **0.984** |
| Accuracy at P < 0.05, biological data (%) | 74.9 | 70.9 | 85.0 | 81.4 | **92.3** |
| AUC, synthetic data | 0.876 | 0.911 | 0.877 | 0.936 | **0.953** |
| Accuracy at P < 0.05, synthetic data (%) | 75.7 | 60.3 | 72.0 | 84.3 | **87.2** |
| Period error (h) | 2.13 | 1.66 | 2.04 | 1.31 | **1.28** |
| Phase error (h) | 1.38 | 1.33 | 1.37 | 0.99 | **0.97** |
| Relative amplitude error | 0.41 | 1.20 | 0.30 | 0.39 | **0.27** |

<details>
<summary>ROC and accuracy curves</summary>

![ROC and accuracy curves](docs/results.png)

ARS: ARSER, LS: Lomb-Scargle, JTK: JTK_CYCLE, BC: BIO_CYCLE, BC2: BIO_CYCLE.2.

</details>

---

## Synthetic data

The networks are trained only on synthetic trajectories: eight periodic types (green) and four aperiodic types (red), with noise, outliers, and random amplitudes and offsets.

<p align="center">
  <img src="docs/synthetic_examples.png" width="520" alt="Synthetic trajectory types">
</p>

**Training generator** (`recipe_test/scripts/gen2.py`, `data.py`). Writes the 5 million training trajectories of one sampling design to `recipe_test/work/streams/`:

```bash
python recipe_test/scripts/data.py stream R005 every4h_x6_0-20 1
```

**Testing generator** (`benchmark/scripts/make_data_biocycle_new.py`). Writes a held-out test set of 5,000 periodic and 5,000 aperiodic trajectories, their true parameters, and the positions of the removed time points to `benchmark/data/test_sets/`:

```bash
python benchmark/scripts/make_data_biocycle_new.py --grids every4h_x6_0-20
```

---

## Sampling designs

Networks are included for the designs listed in `benchmark/data/grids.tsv` (even) and `benchmark/data/grids_uneven.tsv` (uneven), among them:

| Design | Name | | Design | Name |
|---|---|---|---|---|
| 6 h x 4 | `every6h_x4_0-18` | | 2 h x 12 | `every2h_x12_0-22` |
| 4 h x 6 | `every4h_x6_0-20` | | 4 h x 12 | `every4h_x12_0-44` |
| 3 h x 8 | `every3h_x8_0-21` | | 2 h x 24 | `every2h_x24_0-46` |
| 6 h x 8 | `every6h_x8_0-42` | | 1 h x 48 | `every1h_x48_1-48` |

Only the spacing matters: samples at ZT2, ZT6, ..., ZT22 use the 4 h x 6 networks.

### Other sampling designs

1. Add a row to `benchmark/data/grids_uneven.tsv` with a name, the sampling times starting at 0, and a label. Columns are separated by tabs, and the last one stays empty.
2. Generate the training data and train the two networks, preferably on a GPU:

```bash
python recipe_test/scripts/data.py stream R005 NAME 1
python recipe_test/scripts/train.py R005 cls NAME 1
python recipe_test/scripts/train.py R005 per NAME 1
```

`BioCycle2.py` then finds the new networks by their sampling times.

---

## Project structure

```
BIO_CYCLE2/
├── BioCycle2.py                        # Main script
├── benchmark/
│   ├── scripts/
│   │   ├── score_biocycle_new.py       # Periodicity score, period, phase, amplitude
│   │   ├── bio_comparison.py           # Replicate variability and P-value combination
│   │   └── make_data_biocycle_new.py   # Testing generator
│   ├── methods/
│   │   ├── biocycle_new/               # Network definitions and trained networks
│   │   └── scatter_null/               # Null distribution of the variability score
│   └── data/                           # Sampling designs
├── recipe_test/scripts/                # Training generator and network training
├── alpha_null_v2/data/                 # Null distribution of the periodicity score
├── example/                            # Example input
└── docs/                               # Figures
```

---

## Citation

The BIO_CYCLE.2 manuscript is in preparation. Until it is published, please cite:

> Agostinelli F, Ceglia N, Shahbaba B, Sassone-Corsi P, Baldi P. What time is it? Deep learning approaches for circadian rhythms. *Bioinformatics* 32(12):i8-i17, 2016.

## Contact

Pierre Baldi, [pfbaldi@ics.uci.edu](mailto:pfbaldi@ics.uci.edu)
