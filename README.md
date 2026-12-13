# iomt-gan

Code and run records for *Leakage-controlled evaluation of a conditional generative adversarial network for attack
detection and secure transmission in the Internet of Medical Things* (submitted to *Scientific Reports*).

The study compares a conditional GAN detector with Random Forest, gradient-boosted trees, an MLP, an MLP with SMOTE
and an MLP with WGAN-GP augmentation on WUSTL-EHMS-2020 and CICIoMT2024, over ten seeds. On CICIoMT2024 the
published `iat` column behaves like a capture timestamp; every analysis on that dataset is therefore run both with
all published features and with `iat` removed. The repository also contains the keyed payload code that runs inside
AES-256-GCM and the per-record overhead measurement.

## Setup

Python 3.10 or later. Exact versions used for the reported runs are in `requirements-lock.txt` (CPU only).

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

## Data

The datasets are not redistributed here. Download them from their original sources and place them as described in
[data/README.md](data/README.md).

## Reproduce the tables and figures from the saved runs

`results/raw/` holds one JSON file per run (config hash, dataset hash, seed, hyperparameters, metrics and training
curves). Tables and figures can be rebuilt from these files without retraining and without the datasets:

```bash
python scripts/08_make_report.py        # CSV/Markdown tables in results/tables, figures in results/figures
python scripts/11_make_si_tables.py     # Supplementary Tables S4-S19 as LaTeX (sr/si_tables.tex)
python scripts/12_make_main_tables.py   # main Tables 1-4 as LaTeX (results/tables/main_tables.tex)
```

The dataset tables use the summaries in `data/interim/*.json` and `data/processed/<dataset>/seed_<seed>/meta.json`
(row and class counts, features used, SHA-256 of the prepared data). They contain no records.

## Rerun the experiments

```bash
python scripts/01_prepare_data.py       # seeded splits, train-only preprocessing
python scripts/02_check_leakage.py      # leakage audit, including the per-class single-feature test
bash scripts/run_all.sh                 # all experiments, then the report
```

A finished run is skipped on restart; changing a relevant setting or the dataset makes it run again. A code change
does not, so add `--force` or clear `results/raw/` after editing code. Failed runs are listed in
`results/logs/failures.csv`. Hyperparameters were chosen on the validation split of development seed 7 only
(`scripts/03_tune_hparams.py`, `scripts/90_dev_search.py`, `scripts/91_dev_tx_search.py`; records in
`results/tuning/`), then frozen in `configs/default.yaml`. The whole pipeline can be tested on generated data first;
those outputs go to `results/smoke/` and are not study results:

```bash
python scripts/00_make_smoke_data.py --config configs/smoke.yaml
bash scripts/run_all.sh configs/smoke.yaml
```

| Script | Analysis in the paper | Runs |
| --- | --- | --- |
| `04_run_e1_detection.py` | Detector comparison with all published features | 6 methods x 2 datasets x 10 seeds |
| `05_run_e2_ablation.py` | Ablation of MAT, SAL and the encoding (CICIoMT2024) | 3 variants x 10 seeds |
| `09_run_e5_encoding.py` | Encoding variants (bins, `iat` only, all but `iat`) | 90 runs |
| `10_run_e6_clockfree.py` | CICIoMT2024 without `iat` | 8 methods x 10 seeds |
| `06_run_e3_transmission.py` | Keyed payload code and unkeyed control | 2 methods x 10 seeds |
| `07_run_e4_overhead.py` | Size and single-thread latency | no training except the deployed models |

## Layout

```text
configs/                  default.yaml (frozen study settings), smoke.yaml
data/                     see data/README.md; raw data are not committed
scripts/                  numbered steps, one command each
src/iomt_gan/
  data/                   loaders, seeded splits, column exclusion, generated test data
  models/                 GAN detector, MAT/SAL modules, piecewise-linear encoding, MLP, payload codec
  security/channel.py     AES-256-GCM, HKDF key derivation, replay guard
  training/               classifier, GAN, payload codec and eavesdropper training
  evaluation/             metrics, leakage audit, statistics, tables, figures
  experiments/            one module per analysis, tuning, resumable runner
tests/
results/
  raw/e1..e6/<dataset>/<method>/seed_<seed>.json
  leakage/                leakage audit per dataset
  tuning/                 every validation candidate
  tables/                 generated tables
```

## Scope of the security claims

- Confidentiality, integrity and replay protection of packets come from AES-256-GCM and the counter check.
- The keyed payload code is an empirical additional layer. It has no security proof and was tested against one
  neural eavesdropper only.
- The evaluation keys are derived from the seed for reproducibility. Do not use this key handling in a deployment.
