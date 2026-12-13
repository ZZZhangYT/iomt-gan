"""Build interim files and the fixed split of every seed."""
import argparse

from iomt_gan.config import load_config
from iomt_gan.data import DATASETS
from iomt_gan.data.loaders import BUILDERS
from iomt_gan.data.splits import get_split

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--datasets", nargs="*", default=list(DATASETS))
args = parser.parse_args()

cfg = load_config(args.config)
for dataset in args.datasets:
    BUILDERS[dataset](cfg)
    for seed in [*cfg["project"]["seeds"], cfg["project"]["dev_seed"]]:
        split = get_split(cfg, dataset, seed)
        print(dataset, "seed", seed, "train/val/test:", len(split.y_train), len(split.y_val), len(split.y_test), "features:", split.n_features)
