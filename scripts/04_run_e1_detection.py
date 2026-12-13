"""E1: 6 methods x 2 datasets x 5 seeds."""
import sys

from iomt_gan.data import DATASETS
from iomt_gan.experiments.detection import E1_METHODS, run_detection
from iomt_gan.experiments.runner import common_args, config_from, run_grid

args = common_args(__doc__).parse_args()
cfg = config_from(args)
failed = run_grid(cfg, "e1", args.datasets or DATASETS, args.methods or E1_METHODS, args.seeds or cfg["project"]["seeds"], run_detection, args.force)
sys.exit(1 if failed else 0)
