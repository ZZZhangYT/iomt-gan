"""Validation-only search for the payload codec on the development seed.

For every candidate the codec is trained on the training payloads, then a fresh eavesdropper of the
same kind used in E3 is trained on training codes and both decoders are scored on the validation
payloads. The test split is never read. The fresh attacker early-stops on the validation payloads,
so its error here is if anything optimistic for the attacker, which is the conservative direction
for choosing the codec.

Example:
    python scripts/91_dev_tx_search.py --set "base:" "strong_eve:transmission.eve_steps=5"
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iomt_gan.config import load_config, set_dotted
from iomt_gan.data.splits import get_split
from iomt_gan.models.transmission import dequantise, quantise
from iomt_gan.training.transmission import random_keys, train_eavesdropper, train_payload_codec
from iomt_gan.utils import get_device, get_logger, set_seed

log = get_logger()

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--set", nargs="+", required=True, help='"label:dotted=value,..." ("label:" means unchanged)')
parser.add_argument("--out", default="results/tuning/dev_tx_search.csv")
args = parser.parse_args()


def parse_value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def split_top_level(body: str) -> list[str]:
    """Split on commas outside brackets, so a list value such as [128,128] stays intact."""
    parts, depth, current = [], 0, []
    for ch in body:
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return [p.strip() for p in parts if p.strip()]


base = load_config(args.config)
seed = base["project"]["dev_seed"]
device = get_device(base)
bio = get_split(base, "wustl", seed).bio
rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))


@torch.no_grad()
def codes(encoder, X, bits):
    # One independent key per record, matching E3. A constant key would turn the keyed codec into an
    # ordinary autoencoder and make the eavesdropper look far weaker than it is.
    key = random_keys(len(X), bits, device)
    q = quantise(encoder(torch.as_tensor(X, device=device), key)).cpu().numpy().astype(np.uint16)
    return q, dequantise(torch.as_tensor(q.astype(np.float32))).numpy(), key


rows = []
for spec in args.set:
    label, _, body = spec.partition(":")
    changes = {}
    for item in split_top_level(body):
        name, _, value = item.partition("=")
        changes[name.strip()] = parse_value(value.strip())
    cfg = base
    for name, value in changes.items():
        cfg = set_dotted(cfg, name, value)
    c = cfg["transmission"]
    bits = c["key_bits"]

    started = time.perf_counter()
    set_seed(seed)
    encoder, decoder, info = train_payload_codec(bio["train"], bio["val"], c, device, keyed=True)
    _, c_tr, k_tr = codes(encoder, bio["train"], bits)
    q_va, c_va, k_va = codes(encoder, bio["val"], bits)
    with torch.no_grad():
        x_bob = decoder(torch.as_tensor(c_va, device=device), k_va).cpu().numpy()
    eve = train_eavesdropper(c_tr, bio["train"], c_va, bio["val"], c, device)
    with torch.no_grad():
        x_eve = eve(torch.as_tensor(c_va, device=device)).cpu().numpy()

    mean_guess = rmse(np.zeros_like(bio["val"]), bio["val"])
    row = {
        "label": label,
        "changes": json.dumps(changes, sort_keys=True),
        "val_bob_rmse": round(rmse(x_bob, bio["val"]), 4),
        "val_eve_rmse": round(rmse(x_eve, bio["val"]), 4),
        "val_mean_guess_rmse": round(mean_guess, 4),
        "val_eve_ratio": round(rmse(x_eve, bio["val"]) / mean_guess, 4),
        "inner_eve_mse": round(info["history"][-1]["val_eve_mse"], 4),
        "seconds": round(time.perf_counter() - started, 1),
    }
    rows.append(row)
    log.info("%s", {k: v for k, v in row.items() if k != "changes"})

table = pd.DataFrame(rows)
path = Path(base["_root"]) / args.out
path.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(path, mode="a", header=not path.exists(), index=False)
print(table.drop(columns=["changes"]).to_string(index=False))
