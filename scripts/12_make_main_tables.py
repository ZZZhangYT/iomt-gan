"""Write Tables 1 to 4 of the Scientific Reports manuscript from results/tables/*.csv.

The journal asks for a single .tex file, so the tables are placed into sr/manuscript.tex between
the markers %BEGIN-GENERATED-TABLES and %END-GENERATED-TABLES rather than included.
Run scripts/08_make_report.py first.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
TEX = ROOT / "sr" / "manuscript.tex"
BEGIN, END = "%BEGIN-GENERATED-TABLES", "%END-GENERATED-TABLES"
METHODS = ["RF", "GBDT", "MLP", "MLP + SMOTE", "MLP + WGAN-GP", "GAN detector"]
NAMES = {"RF": "Random Forest"}


def read(stem: str) -> pd.DataFrame:
    return pd.read_csv(T / f"{stem}.csv")


def pm(text: str, scale: float = 1.0, digits: int = 4) -> str:
    mean, sd = (float(x) for x in str(text).split("±"))
    return f"{mean * scale:.{digits}f} $\\pm$ {sd * scale:.{digits}f}"


def p(text: str) -> str:
    m = re.match(r"p ([<>=]) ([0-9.]+)", str(text))
    return f"{m.group(1) if m.group(1) != '=' else ''}{m.group(2)}".replace("<", "$<$").replace(">", "$>$")


def signed(text: str) -> str:
    return str(text).replace("-", "$-$")


def table_detection() -> str:
    e1, e6 = read("table4_detection"), read("table10_clockfree_detection")
    blocks = [("WUSTL-EHMS-2020", e1[e1["Dataset"] == "WUSTL-EHMS-2020"]),
              ("CICIoMT2024, all published features", e1[e1["Dataset"] == "CICIoMT2024"]),
              ("CICIoMT2024, without the \\texttt{iat} column", e6)]
    rows = []
    for title, df in blocks:
        rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{{title}}}}}\\\\")
        for m in METHODS:
            r = df[df["Method"] == m].iloc[0]
            rng = signed(r["Macro-F1 range"]).replace(", ", " to ").strip("[]")
            rows.append(f"{NAMES.get(m, m)} & {pm(r['Macro-F1'])} & {rng} & {pm(r['False alarm rate'], 100, 2)}\\\\")
    return (
        "\\begin{table}[p]\n\\caption{\\textbf{Test performance of the six detectors.} Macro-F1 (mean $\\pm$ s.d. and range) and false alarm rate "
        "(FAR, mean $\\pm$ s.d. of the percentage of benign or normal test records classified as attacks) over $n=10$ seeds. Seed-paired two-sided "
        "$t$-tests and exact permutation tests of each baseline against the GAN detector, Holm-adjusted within each dataset, setting and metric, "
        "are given in Supplementary Tables S6, S7, S11 and S12.}\\label{tab:detection}\n"
        "\\footnotesize\n\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lccc}\n\\toprule\n"
        "Detector & Macro-F1 & Macro-F1 range & FAR (\\%)\\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular*}\n\\end{table}\n"
    )


def effect_row(label: str, setting: str, r: pd.Series, diff="Difference (GAN detector - row)") -> str:
    if diff not in r.index:  # E5 rows are differences from their own reference
        diff = next(c for c in r.index if str(c).startswith("Difference"))
    ci = signed(r["95% CI"]).strip("[]").replace(", ", " to ")
    return f"{label} & {setting} & {signed(r[diff])} ({ci}) & {p(r['Holm p'])} & {p(r['Permutation Holm p'])}\\\\"


def table_effects() -> str:
    abl, enc, cf, clock = read("table5_ablation"), read("table8_encoding_analysis"), read("table11_clockfree_encoding"), read("table12_clock_effect")

    def pick(df: pd.DataFrame, col: str, value: str, Dataset: str | None = None) -> pd.Series:
        mask = df[col] == value
        if Dataset is not None:
            mask &= df["Dataset"] == Dataset
        return df[mask].iloc[0]

    rows = ["\\multicolumn{5}{@{}l}{\\textit{Numeric encoding (with $-$ without)}}\\\\"]
    rows.append(effect_row("GAN detector", "CIC, all", pick(abl, "Variant", "Without numeric encoding")))
    rows.append(effect_row("MLP", "CIC, all", pick(enc, "Variant", "MLP without encoding", Dataset="CICIoMT2024")))
    rows.append(effect_row("GAN detector", "CIC, no \\texttt{iat}", pick(cf, "Detector", "GAN detector"), "Difference (with - without)"))
    rows.append(effect_row("MLP", "CIC, no \\texttt{iat}", pick(cf, "Detector", "MLP"), "Difference (with - without)"))
    w = enc[enc["Dataset"] == "WUSTL-EHMS-2020"]
    rows.append(effect_row("GAN detector", "WUSTL", w[w["Variant"] == "Without numeric encoding"].iloc[0]))
    rows.append(effect_row("MLP", "WUSTL", w[w["Variant"] == "MLP without encoding"].iloc[0]))
    rows.append("\\multicolumn{5}{@{}l}{\\textit{Training modules of the GAN detector (full $-$ ablated)}}\\\\")
    rows.append(effect_row("Without MAT", "CIC, all", pick(abl, "Variant", "Without MAT")))
    rows.append(effect_row("Without SAL", "CIC, all", pick(abl, "Variant", "Without SAL")))
    rows.append("\\multicolumn{5}{@{}l}{\\textit{\\texttt{iat} column (with $-$ without), CICIoMT2024}}\\\\")
    labels = {"Without numeric encoding": "GAN detector, no encoding", "MLP without encoding": "MLP, no encoding"}
    for _, r in clock.iterrows():
        name = labels.get(r["Method"], NAMES.get(r["Method"], r["Method"]))
        rows.append(effect_row(name, "CIC", r, "Difference (with - without)"))
    return (
        "\\begin{table}[p]\n\\caption{\\textbf{Effects of the numeric encoding, the training modules and the \\texttt{iat} column on test Macro-F1.} "
        "Each row is a seed-paired comparison over $n=10$ seeds: mean difference with its 95\\% confidence interval, and Holm-adjusted $P$ values of the $t$-test and of the exact sign-flip permutation test (smallest attainable "
        "unadjusted value 0.002); $t$ statistics are given in Supplementary Tables S9, S10, S14 and S15. Families: the three ablations; the encoding variants within each dataset; the two encoding comparisons without \\texttt{iat}; "
        "and the eight \\texttt{iat} comparisons. Perm. $P$, Holm-adjusted permutation $P$. CIC, CICIoMT2024 (all, all published features; no \\texttt{iat}, without the \\texttt{iat} column); WUSTL, WUSTL-EHMS-2020; MAT, minority-aware training; SAL, stabilized adversarial learning.}"
        "\\label{tab:effects}\n\\scriptsize\\setlength{\\tabcolsep}{2pt}\n\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}llccc}\n\\toprule\n"
        "Detector & Data & Difference (95\\% CI) & Holm $P$ & Perm. $P$\\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular*}\n\\end{table}\n"
    )


def table_transmission() -> str:
    """Read the raw E3 run files, so three-decimal values are rounded once from the full values."""
    import numpy as np

    from iomt_gan.config import load_config
    from iomt_gan.evaluation.report import load_runs

    cfg = load_config(str(ROOT / "configs" / "default.yaml"))
    runs = load_runs(cfg, "e3")["wustl"]
    seeds = [s for s in cfg["project"]["seeds"] if s in runs["proposed"] and s in runs["autoencoder"]]

    def cell(method: str, key: str) -> str:
        if key not in runs[method][seeds[0]]:
            return "--"
        v = np.array([runs[method][s][key] for s in seeds], float)
        return f"{v.mean():.3f} $\\pm$ {v.std(ddof=1):.3f}"

    measures = [("Receiver RMSE", "bob_rmse_standardised"),
                ("Eavesdropper RMSE", "eve_rmse_standardised"),
                ("Eavesdropper RMSE / mean-guess RMSE", "eve_to_mean_guess_ratio"),
                ("Receiver RMSE with keys of another master key", "wrong_key_rmse_standardised"),
                ("Share of modified packets rejected", "tamper_rejection_rate"),
                ("Share of replayed packets rejected", "replay_rejection_rate")]
    rows = [f"{name} & {cell('proposed', key)} & {cell('autoencoder', key) if key != 'wrong_key_rmse_standardised' else '--'}\\\\"
            for name, key in measures]
    size = int(runs["proposed"][seeds[0]]["packet_bytes"])
    rows.append(f"Packet size (bytes) & {size} & {int(runs['autoencoder'][seeds[0]]['packet_bytes'])}\\\\")
    guess = cell("proposed", "mean_guess_rmse_standardised")
    return (
        "\\begin{table}[p]\n\\caption{\\textbf{Protection of biometric payloads on WUSTL-EHMS-2020.} Root-mean-square error (RMSE) in standardized units "
        f"and rejection rates, mean $\\pm$ s.d. over $n={len(seeds)}$ seeds. The RMSE of guessing the training mean is {guess}. Modified packets are 1,000 one-bit "
        "modifications per run. Tests of the receiver and eavesdropper errors are given in Supplementary Table S18.}"
        "\\label{tab:transmission}\n\\footnotesize\n\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lcc}\n\\toprule\n"
        "Measure & Keyed codec & Unkeyed control\\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular*}\n\\end{table}\n"
    )


def table_overhead() -> str:
    o = read("table7_overhead")
    o = o[o["Dataset"] == "WUSTL-EHMS-2020"]
    labels = {}
    rows = []
    for _, r in o.iterrows():
        params = f"{int(r['Parameters (RF: tree nodes)']):,}" if str(r["Parameters (RF: tree nodes)"]).isdigit() else "--"
        if r["Component"] in ("Random Forest detector", "GBDT detector"):
            params += " nodes"
        macs = f"{int(r['MACs']):,}" if str(r["MACs"]).isdigit() else "--"
        rows.append(f"{labels.get(r['Component'], r['Component'])} & {params} & {macs} & {float(r['Median latency (us)']):,.1f} & "
                    f"{float(r['95th percentile latency (us)']):,.1f}\\\\")
    return (
        "\\begin{table}[p]\n\\caption{\\textbf{Size and single-thread latency per record on WUSTL-EHMS-2020.} Median and 95th percentile of 2,000 "
        "calls after 200 warm-up calls (100 calls for the tree ensembles) on one thread of an AMD Ryzen 7 5800X. MACs, multiply-accumulate operations. "
        "CICIoMT2024 values are given in Supplementary Table S19.}\\label{tab:overhead}\n\\footnotesize\n"
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lrrrr}\n\\toprule\n"
        "Component & Parameters & MACs & Median ($\\mu$s) & 95th percentile ($\\mu$s)\\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular*}\n\\end{table}\n"
    )


def main() -> None:
    block = "\n".join([BEGIN, "% Generated by scripts/12_make_main_tables.py from results/tables; do not edit by hand.",
                       table_detection(), table_effects(), table_transmission(), table_overhead(), END])
    if not TEX.exists():
        out = ROOT / "results" / "tables" / "main_tables.tex"
        out.write_text(block + "\n", encoding="utf-8")
        print(f"{TEX} not found; tables written to {out}")
        return
    text = TEX.read_text(encoding="utf-8")
    if BEGIN in text:
        text = re.sub(re.escape(BEGIN) + ".*?" + re.escape(END), lambda _: block, text, flags=re.S)
    else:
        text = text.replace("%PLACEHOLDER_DISPLAY_ITEMS", block)
    TEX.write_text(text, encoding="utf-8")
    print("Tables written into", TEX)


if __name__ == "__main__":
    main()
