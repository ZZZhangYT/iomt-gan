"""Rebuild the raw CICIoMT2024 CSV layout expected by data/README.md from the merged parquet.

The parquet in Dataset/CICIoMT2024/Core Processed Data keeps the original file name and
the official partition of every row, so each row goes back to
data/raw/ciciomt2024/WiFi_and_MQTT/attacks/csv/<train|test>/<source_file>.
Rows with split == "profiling" are not attack-folder files and are not exported.
"""
import argparse
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--parquet", default="Dataset/CICIoMT2024/Core Processed Data/wifi_mqtt_clean.parquet")
parser.add_argument("--out", default="data/raw/ciciomt2024/WiFi_and_MQTT/attacks/csv")
args = parser.parse_args()

META = ["label", "source_file", "protocol", "split"]
frame = pd.read_parquet(args.parquet)
features = [c for c in frame.columns if c not in META]
for (part, name), rows in frame[frame["split"].isin(["train", "test"])].groupby(["split", "source_file"], sort=True):
    folder = Path(args.out) / part
    folder.mkdir(parents=True, exist_ok=True)
    rows[features].to_csv(folder / name, index=False)
    print(part, name, len(rows))
