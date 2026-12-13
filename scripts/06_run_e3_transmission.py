"""E3: proposed payload layer and autoencoder control on WUSTL biometrics."""
import sys

from iomt_gan.experiments.runner import common_args, config_from, run_grid
from iomt_gan.experiments.transmission import E3_METHODS, run_transmission

args = common_args(__doc__, datasets=False).parse_args()
cfg = config_from(args)
failed = run_grid(cfg, "e3", ["wustl"], args.methods or E3_METHODS, args.seeds or cfg["project"]["seeds"], run_transmission, args.force)
sys.exit(1 if failed else 0)
