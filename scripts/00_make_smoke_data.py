"""Create generated files with the public datasets' layout, for pipeline testing only."""
import argparse

from iomt_gan.config import load_config
from iomt_gan.data.smoke_data import write_cic, write_wustl

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/smoke.yaml")
args = parser.parse_args()

cfg = load_config(args.config)
if not cfg["project"]["is_smoke"]:
    raise SystemExit("Generated data may only be written with a smoke configuration.")
write_wustl(cfg)
write_cic(cfg)
print("Generated smoke-test data.")
