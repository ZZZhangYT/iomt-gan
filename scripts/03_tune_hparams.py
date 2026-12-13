"""Small validation-only grid on dev_seed. Copy the chosen values into the config by hand."""
import argparse

from iomt_gan.config import load_config
from iomt_gan.data import DATASETS
from iomt_gan.experiments.tuning import tune

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--datasets", nargs="*", default=list(DATASETS))
args = parser.parse_args()

print(tune(load_config(args.config), args.datasets).to_string(index=False))
