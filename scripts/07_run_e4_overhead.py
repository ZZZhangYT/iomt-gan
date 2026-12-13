"""E4: single-thread CPU cost and packet size. Close other programs before running."""
import argparse

from iomt_gan.config import load_config
from iomt_gan.data import DATASETS
from iomt_gan.experiments.overhead import run_overhead
from iomt_gan.utils import ResultStore

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--datasets", nargs="*", default=list(DATASETS))
args = parser.parse_args()

cfg = load_config(args.config)
store = ResultStore(cfg, "e4")
for dataset in args.datasets:
    store.save(dataset, "overhead", cfg["project"]["dev_seed"], run_overhead(cfg, dataset))
    print("Finished", dataset)
