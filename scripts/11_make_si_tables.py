"""Write the Supplementary Information tables (sr/si_tables.tex) from the generated result tables.

Every number in the Supplementary tables comes from results/tables/*.csv or results/tuning, so
the text cannot drift from the run files. Run scripts/08_make_report.py first.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
OUT = ROOT / "sr" / "si_tables.tex"


def cell(value) -> str:
    if pd.isna(value):
        return "--"
    text = str(value)
    text = re.sub(r"\bp ([<>=]) ([0-9.]+)", lambda m: f"$P{m.group(1)}{m.group(2)}$", text)
    text = text.replace("±", "$\\pm$").replace("%", "\\%").replace("_", "\\_").replace("&", "\\&")
    text = text.replace(" - row", " $-$ row").replace(" - ", " $-$ ")
    text = re.sub(r"^-(\d)", r"$-$\1", text)
    text = re.sub(r"\[-(\d)", r"[$-$\1", text)
    text = re.sub(r", -(\d)", r", $-$\1", text)
    return text


def header(name: str) -> str:
    name = name.replace("(us)", "($\\mu$s)").replace("Raw p", "Raw $P$").replace("Holm p", "Holm $P$")
    name = name.replace("Permutation Holm $P$", "Perm. Holm $P$").replace("Shapiro p", "Shapiro $P$")
    return cell(name) if "$" not in name else name


def table(df: pd.DataFrame, caption: str, label: str, size: str = "\\scriptsize", landscape: bool = False,
          drop: tuple = (), longtable: bool = False, cols: str | None = None) -> str:
    df = df.drop(columns=[c for c in drop if c in df.columns])
    cols = cols or "l" * len(df.columns)
    head = " & ".join(header(c) for c in df.columns) + "\\\\"
    body = "\n".join(" & ".join(cell(v) for v in row) + "\\\\" for row in df.itertuples(index=False))
    if longtable:
        out = (f"{size}\n\\begin{{longtable}}{{@{{}}{cols}@{{}}}}\n\\caption{{{caption}}}\\label{{{label}}}\\\\\n"
               f"\\toprule\n{head}\n\\midrule\n\\endfirsthead\n\\toprule\n{head}\n\\midrule\n\\endhead\n"
               f"{body}\n\\bottomrule\n\\end{{longtable}}\n\\normalsize\n")
    else:
        env = "sidewaystable" if landscape else "table"
        out = (f"\\begin{{{env}}}[!htbp]\n\\centering\n\\caption{{{caption}}}\\label{{{label}}}\n{size}\n"
               f"\\setlength{{\\tabcolsep}}{{3pt}}\n\\resizebox{{\\linewidth}}{{!}}{{%\n\\begin{{tabular}}{{@{{}}{cols}@{{}}}}\n\\toprule\n{head}\n\\midrule\n"
               f"{body}\n\\bottomrule\n\\end{{tabular}}}}\n\\end{{{env}}}\n")
    return out + "\n"


def read(stem: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / f"{stem}.csv")


def tuning() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "results" / "tuning" / "dev_search.csv")
    # Six further GBDT evaluations (early stopping and regularization) recorded in
    # results/logs/dev_gbdt_fairness.log; PR-AUC was not logged for them.
    extra = pd.read_csv(ROOT / "results" / "tuning" / "dev_gbdt_fairness.csv")
    d = pd.concat([d, extra], ignore_index=True)

    def changes(text: str) -> str:
        items = json.loads(text) if isinstance(text, str) and text.strip() else {}
        return "; ".join(f"{k.split('.')[-1]}={v}" for k, v in items.items()) or "frozen base"

    fmt = lambda v: "--" if pd.isna(v) else f"{v:.4f}"
    method = {"proposed": "GAN detector", "rf": "Random Forest", "gbdt": "GBDT", "mlp": "MLP", "mlp_smote": "MLP + SMOTE",
              "mlp_wgangp": "MLP + WGAN-GP", "no_embedding": "GAN detector, no encoding"}
    return pd.DataFrame({
        "Dataset": d["dataset"].map({"wustl": "WUSTL", "ciciomt2024": "CIC"}),
        "Method": d["method"].map(lambda m: method.get(m, m)), "Candidate": d["label"], "Changes from base": d["changes"].map(changes),
        "Val. Macro-F1": d["val_macro_f1"].map(fmt), "Val. PR-AUC": d["val_pr_auc"].map(fmt),
    })


def audit() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, test_rows = [], []
    for key, name in (("ciciomt2024", "CICIoMT2024"), ("wustl", "WUSTL-EHMS-2020")):
        r = json.loads((ROOT / "results" / "leakage" / f"{key}.json").read_text(encoding="utf-8"))
        averaged = r["single_feature_all"]
        for feature, cls, score in r["single_feature_per_class_all"][:10]:
            rows.append({"Dataset": name, "Feature": feature, "Class": cls, "One-vs-rest F1": f"{score:.3f}",
                         "Class-averaged Macro-F1": f"{averaged[feature]:.3f}", "Flagged": "yes" if score >= 0.99 else "no"})
        for feature, result in r.get("flagged_feature_depth8_test", {}).items():
            row = {"Dataset": name, "Feature": feature}
            row.update({c: f"{v:.3f}" for c, v in result["per_class_f1"].items()})
            row["Macro-F1"] = f"{result['macro_f1']:.3f}"
            test_rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(test_rows)


def _tabular(df: pd.DataFrame) -> str:
    head = " & ".join(header(c) for c in df.columns) + "\\\\"
    body = "\n".join(" & ".join(cell(v) for v in row) + "\\\\" for row in df.itertuples(index=False))
    return (f"\\resizebox{{\\linewidth}}{{!}}{{%\n\\begin{{tabular}}{{@{{}}{'l' * len(df.columns)}@{{}}}}\n\\toprule\n{head}\n\\midrule\n"
            f"{body}\n\\bottomrule\n\\end{{tabular}}}}\n")


def audit_table(per_class: pd.DataFrame, depth8: pd.DataFrame) -> str:
    """Per-class audit (panel a) and the depth-8 test check on flagged features (panel b) in one table."""
    caption = ("\\textbf{Per-class single-feature leakage audit on development seed 7.} "
               "\\textbf{a}, The ten highest one-vs-rest validation F1 scores of a depth-3 decision tree trained on one feature, "
               "for each dataset, with the class-averaged Macro-F1 of the same feature; a pair is flagged at 0.99. "
               "\\textbf{b}, Test-set F1 of a depth-8 decision tree trained on the flagged feature alone; no feature was flagged on "
               "WUSTL-EHMS-2020. Training, validation and test rows were subsampled to at most 50,000.")
    return (f"\\begin{{table}}[!htbp]\n\\centering\n\\caption{{{caption}}}\\label{{tab:audit}}\n\\scriptsize\n"
            f"\\setlength{{\\tabcolsep}}{{3pt}}\n\\textbf{{a}}\\par\\smallskip\n{_tabular(per_class)}"
            f"\\bigskip\n\\textbf{{b}}\\par\\smallskip\n{_tabular(depth8)}\\end{{table}}\n\n")


GAN = "The GAN detector is the reference; each row is compared with it. "
PER_CLASS_DROP = ("Recall Normal", "Recall Attack")


def main() -> None:
    t = lambda df, cap, lab, **kw: table(df, cap, lab, **kw)
    parts = []
    parts.append(t(tuning(), "\\textbf{Every hyperparameter candidate and its validation score on development seed 7.} "
                   "Candidates are listed in the order they were run; the test data were not read. The last six GBDT rows were recorded in a "
                   "separate run log without PR-AUC; ``frozen (re-evaluation)'' repeats the selected setting. WUSTL, WUSTL-EHMS-2020; CIC, CICIoMT2024.",
                   "tab:tuning", longtable=True, size="\\tiny", cols=">{\\raggedright\\arraybackslash}p{0.95cm}>{\\raggedright\\arraybackslash}p{2.0cm}>{\\raggedright\\arraybackslash}p{3.0cm}>{\\raggedright\\arraybackslash}p{4.2cm}ll"))
    per_class, depth8 = audit()
    parts.append(audit_table(per_class, depth8))
    parts.append(t(read("table4_detection"), "\\textbf{Detection with all published features.} " + GAN + "Family: five baselines within each dataset.", "tab:e1", landscape=True))
    parts.append(t(read("table4_false_alarm_tests"), "\\textbf{False alarm rate with all published features.} Declared secondary family, within each dataset.", "tab:e1far"))
    pc = read("tableS1_per_class_recall")
    cic = pc[pc["Dataset"] == "CICIoMT2024"].drop(columns=list(PER_CLASS_DROP))
    wustl = pc[pc["Dataset"] == "WUSTL-EHMS-2020"][["Dataset", "Method", *PER_CLASS_DROP]]
    wustl = wustl.rename(columns={"Recall Normal": "Recall Benign", "Recall Attack": "Recall attack (all classes)"})
    parts.append(t(pd.concat([cic, wustl], ignore_index=True), "\\textbf{Per-class test recall with all published features, including the ablations of the GAN detector.} "
                   "Mean $\\pm$ s.d. On WUSTL-EHMS-2020 the task is binary; its normal class is listed under Benign and its attack class in the last column.",
                   "tab:e1recall", landscape=True))
    parts.append(t(read("table5_ablation"), "\\textbf{Ablation of the GAN detector on CICIoMT2024 with all published features.} " + GAN + "Family: the three ablations.", "tab:e2", landscape=True))
    parts.append(t(read("table8_encoding_analysis"), "\\textbf{Encoding variants.} MLP variants are compared with the MLP using 32 bins, and the GAN detector "
                   "without encoding on WUSTL-EHMS-2020 with the GAN detector (Reference column). Family: the variants within each dataset.", "tab:e5", landscape=True))
    parts.append(t(read("table10_clockfree_detection"), "\\textbf{Detection on CICIoMT2024 without the \\texttt{iat} column.} " + GAN + "Family: the five baselines.", "tab:e6", landscape=True))
    parts.append(t(read("table10_clockfree_false_alarm_tests"), "\\textbf{False alarm rate on CICIoMT2024 without the \\texttt{iat} column.} Declared secondary family.", "tab:e6far"))
    parts.append(t(read("table10_clockfree_per_class_recall"), "\\textbf{Per-class test recall on CICIoMT2024 without the \\texttt{iat} column.} Mean $\\pm$ s.d.", "tab:e6recall"))
    parts.append(t(read("table12_clock_effect"), "\\textbf{Macro-F1 of each detector on CICIoMT2024 with and without the \\texttt{iat} column.} Family: the eight detectors.", "tab:clock", landscape=True))
    parts.append(t(read("table11_clockfree_encoding"), "\\textbf{Encoding ablation on CICIoMT2024 without the \\texttt{iat} column.} Family: the two detectors.", "tab:e6enc", landscape=True))
    parts.append(t(read("table13_merged_flood"), "\\textbf{Macro-F1 on CICIoMT2024 when DDoS and DoS are merged after prediction.} Descriptive; computed from the saved "
                   "test confusion matrices over five classes. Mean $\\pm$ s.d. and range.", "tab:merged"))
    gap = pd.concat([read("table9_generalization_gap").assign(Features="All published"),
                     read("table10_clockfree_generalization_gap").assign(Features="Without iat")])
    parts.append(t(gap, "\\textbf{Validation and test Macro-F1.} On CICIoMT2024 the validation rows come from the training captures and the test rows from "
                   "separate captures. Mean $\\pm$ s.d. and range.", "tab:gap"))
    parts.append(t(read("table6_statistical_tests"), "\\textbf{Tests of the payload-protection experiment on WUSTL-EHMS-2020.} Family: the three comparisons.", "tab:e3"))
    parts.append(t(read("table7_overhead"), "\\textbf{Model size and single-thread latency per record.} For the tree ensembles the parameter column gives tree nodes. "
                   "Median and 95th percentile of 2,000 calls after 200 warm-up calls (100 calls for the tree ensembles).", "tab:e4"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("% Generated by scripts/11_make_si_tables.py from results/tables, results/leakage and results/tuning; do not edit by hand.\n\n"
                   + "".join(parts), encoding="utf-8")
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
