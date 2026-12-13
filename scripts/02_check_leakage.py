"""Stop the pipeline if data leakage checks fail."""
import argparse
import json
import sys

from iomt_gan.config import load_config
from iomt_gan.data import DATASETS
from iomt_gan.evaluation.leakage import run_leakage_checks

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--datasets", nargs="*", default=list(DATASETS))
args = parser.parse_args()

cfg = load_config(args.config)
passed = True
for dataset in args.datasets:
    report = run_leakage_checks(cfg, dataset)
    print(json.dumps({k: v for k, v in report.items() if k != "single_feature_top10"}, indent=2, ensure_ascii=False))
    if report["single_feature_warnings"]:
        print(f"WARNING {dataset}: review these near-perfect single features:", report["single_feature_warnings"])
    passed &= report["passed"]
sys.exit(0 if passed else 1)
