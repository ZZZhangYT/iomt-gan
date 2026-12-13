"""E2: remove module A or B on CICIoMT2024. The complete model comes from E1."""
import sys

from iomt_gan.experiments.detection import E2_METHODS, run_detection
from iomt_gan.experiments.runner import common_args, config_from, run_grid

args = common_args(__doc__).parse_args()
cfg = config_from(args)
failed = run_grid(cfg, "e2", args.datasets or ["ciciomt2024"], args.methods or E2_METHODS, args.seeds or cfg["project"]["seeds"], run_detection, args.force)
sys.exit(1 if failed else 0)
