"""E6: the E1 comparison and the encoding ablation on CICIoMT2024 without the capture-clock column."""
import sys

from iomt_gan.experiments.clockfree import DATASET, E6_METHODS, run_clockfree
from iomt_gan.experiments.runner import common_args, config_from, run_grid

args = common_args(__doc__, datasets=False).parse_args()
cfg = config_from(args)
seeds = args.seeds or cfg["project"]["seeds"]
methods = [m for m in E6_METHODS if not args.methods or m in args.methods]
sys.exit(1 if run_grid(cfg, "e6", [DATASET], methods, seeds, run_clockfree, args.force) else 0)
