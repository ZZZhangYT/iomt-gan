"""Generated files with the public datasets' layout. For pipeline testing only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import get_path

WUSTL_NET = [
    "SrcBytes", "DstBytes", "SrcLoad", "DstLoad", "SrcGap", "DstGap", "SIntPkt", "DIntPkt", "SIntPktAct",
    "DIntPktAct", "SrcJitter", "DstJitter", "sMaxPktSz", "dMaxPktSz", "sMinPktSz", "dMinPktSz", "Dur", "Trans",
    "TotPkts", "TotBytes", "Load", "Loss", "pLoss", "pSrcLoss", "pDstLoss", "Rate",
]
CIC_COLUMNS = [f"feature_{i:02d}" for i in range(30)] + ["IAT", "Weight", "AlwaysZero"]
CIC_FILES = {
    "Benign": ["Benign"],
    "DDoS": ["TCP_IP-DDoS-SYN", "TCP_IP-DDoS-UDP"],
    "DoS": ["TCP_IP-DoS-SYN", "TCP_IP-DoS-ICMP"],
    "MQTT": ["MQTT-DDoS-Connect_Flood", "MQTT-Malformed_Data"],
    "Recon": ["Recon-Port_Scan", "Recon-OS_Scan"],
    "Spoofing": ["ARP_Spoofing"],
}
CIC_SIZES = {"Benign": 6000, "DDoS": 5000, "DoS": 4000, "MQTT": 1800, "Recon": 700, "Spoofing": 260}


def write_wustl(cfg: dict, n: int = 6000, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.125).astype(int)
    latent = rng.normal(size=(n, 4))
    weights = rng.normal(size=(len(WUSTL_NET), 4))
    X = latent @ weights.T + rng.normal(scale=0.8, size=(n, len(WUSTL_NET)))
    shift = rng.normal(0, 0.45, len(WUSTL_NET))
    X = np.exp((X + y[:, None] * shift) / 3) * 50
    df = pd.DataFrame(X, columns=WUSTL_NET)
    health = rng.normal(size=(n, 2))
    df["Temp"] = 36.8 + 0.3 * health[:, 0] + rng.normal(0, 0.1, n)
    df["SpO2"] = 97 - 1.2 * health[:, 1] + rng.normal(0, 0.4, n)
    df["Pulse_Rate"] = 76 + 9 * health[:, 0] + rng.normal(0, 2, n)
    df["SYS"] = 122 + 10 * health[:, 1] + rng.normal(0, 4, n)
    df["DIA"] = 78 + 6 * health[:, 1] + rng.normal(0, 3, n)
    df["Heart_rate"] = df["Pulse_Rate"] + rng.normal(0, 1.5, n)
    df["Resp_Rate"] = 16 + 2 * health[:, 0] + rng.normal(0, 1, n)
    df["ST"] = 0.2 * health[:, 1] + rng.normal(0, 0.05, n)
    df["SrcMac"] = np.where(y == 1, "attacker:mac", "gateway:mac")   # deliberate label leak
    df["DstMac"] = "server:mac"
    df["SrcAddr"] = "10.0.0." + pd.Series(rng.integers(1, 5, n)).astype(str)
    df["DstAddr"] = "10.0.1.1"
    df["Sport"] = rng.integers(1024, 65000, n)
    df["Dport"] = 1111
    df["Packet_num"] = np.arange(n)
    df["Dir"] = "->"
    df["Flgs"] = "e"
    df["Attack Category"] = np.where(y == 1, "Spoofing", "normal")
    df["Label"] = y
    df = pd.concat([df, df.iloc[:60]], ignore_index=True)            # deliberate duplicates
    path = get_path(cfg, "raw") / cfg["data"]["wustl"]["csv"]
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def write_cic(cfg: dict, seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    root = get_path(cfg, "raw") / cfg["data"]["ciciomt2024"]["root"] / "WiFi_and_MQTT" / "attacks" / "CSV"
    d = 32
    centres = {name: rng.normal(0, 0.8, d) for name in CIC_FILES}
    factors = rng.normal(size=(d, 5))
    for part, scale, name_part in (("train", 1.0, "train"), ("test", 0.25, "test")):
        folder = root / part
        folder.mkdir(parents=True, exist_ok=True)
        for label, stems in CIC_FILES.items():
            per_file = int(CIC_SIZES[label] * scale / len(stems))
            for stem in stems:
                z = rng.normal(size=(per_file, 5))
                X = centres[label] + z @ factors.T * 0.45 + rng.normal(scale=0.9, size=(per_file, d))
                X = np.column_stack([np.exp(X / 2) * 10, np.zeros(per_file)])
                frame = pd.DataFrame(X, columns=CIC_COLUMNS)
                frame.to_csv(folder / f"{stem}_{name_part}.pcap.csv", index=False)
    # Files that the loader must ignore.
    ignored = root.parent.parent / "profiling" / "CSV" / "train"
    ignored.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"unused": [1, 2]}).to_csv(ignored / "device_profile.csv", index=False)
