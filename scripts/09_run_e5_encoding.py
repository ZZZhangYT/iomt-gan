"""E5: generality, dose-response and localization of the numeric-feature encoding."""
import sys

from iomt_gan.experiments.encoding import E5_PLAN, run_encoding_analysis
from iomt_gan.experiments.runner import common_args, config_from, run_grid

args = common_args(__doc__).parse_args()
cfg = config_from(args)
seeds = args.seeds or cfg["project"]["seeds"]
failed = 0
for dataset in args.datasets or list(E5_PLAN):
    methods = [m for m in E5_PLAN[dataset] if not args.methods or m in args.methods]
    failed += run_grid(cfg, "e5", [dataset], methods, seeds, run_encoding_analysis, args.force)
sys.exit(1 if failed else 0)
