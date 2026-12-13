# Data layout

Download each dataset from its original source and keep its licence terms. Raw data is not stored in the code repository.

```text
data/
├── raw/                                  never edited by hand
│   ├── wustl/wustl-ehms-2020.csv
│   └── ciciomt2024/.../attacks/.../train/*.csv
│       ciciomt2024/.../attacks/.../test/*.csv
├── interim/                              one numeric file per dataset, with its sha256
│   ├── wustl.npz, wustl.json
│   └── ciciomt2024.npz, ciciomt2024.json
└── processed/<dataset>/seed_<seed>/      split indices, train-only preprocessor, class counts
```

| Dataset | Source | Expected location |
| --- | --- | --- |
| WUSTL-EHMS-2020 | https://research.engineering.wustl.edu/~jain/ehms/index.html | Rename the CSV to `data/raw/wustl/wustl-ehms-2020.csv`, or change `data.wustl.csv` |
| CICIoMT2024 | https://www.unb.ca/cic/datasets/iomt-dataset-2024.html | Put the extracted folders under `data/raw/ciciomt2024/` |

CICIoMT2024 files are selected by folder: the path must contain `attacks` and either `train` or `test`, and must not contain `bluetooth`. Class labels come from file names through `cic_label_from_filename`, which stops with an error on an unknown name.

On first use, check `data/interim/*.json`. It records removed duplicates, conflicting labels and invalid rows. These counts belong in the manuscript's preprocessing section.
