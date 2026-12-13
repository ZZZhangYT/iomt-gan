"""Create manuscript Tables 2 and 4 to 7, Table 3, and Figs. 4 to 6 from saved runs."""
import argparse

import numpy as np

from iomt_gan.config import get_path, load_config
from iomt_gan.data import DATASETS
from iomt_gan.evaluation import figures, report

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/default.yaml")
args = parser.parse_args()

cfg = load_config(args.config)
is_smoke = cfg["project"]["is_smoke"]
results = get_path(cfg, "results")
tables, plots = results / "tables", results / "figures"
e1, e2, e3, e4 = (report.load_runs(cfg, e) for e in ("e1", "e2", "e3", "e4"))

report.save_table(report.table_datasets(cfg, list(DATASETS)), tables, "table2_datasets")
report.save_table(report.table_hyperparameters(cfg), tables, "table3_hyperparameters")
report.save_table(report.table_detection(cfg, e1), tables, "table4_detection")
report.save_table(report.table_false_alarm_tests(cfg, e1), tables, "table4_false_alarm_tests")
report.save_table(report.table_per_class(cfg, e1, e2), tables, "tableS1_per_class_recall")
report.save_table(report.table_ablation(cfg, e1, e2), tables, "table5_ablation")
main, tests = report.tables_transmission(cfg, e3)
report.save_table(main, tables, "table6_transmission")
report.save_table(tests, tables, "table6_statistical_tests")
report.save_table(report.tables_overhead(e4), tables, "table7_overhead")
e5 = report.load_runs(cfg, "e5")
report.save_table(report.table_encoding(cfg, e1, e5), tables, "table8_encoding_analysis")
report.save_table(report.table_generalization_gap(cfg, e1), tables, "table9_generalization_gap")
e6 = report.load_runs(cfg, "e6")  # CICIoMT2024 without the capture-clock column
if e6:
    report.save_table(report.table_detection(cfg, e6), tables, "table10_clockfree_detection")
    report.save_table(report.table_false_alarm_tests(cfg, e6), tables, "table10_clockfree_false_alarm_tests")
    report.save_table(report.table_per_class(cfg, e6), tables, "table10_clockfree_per_class_recall")
    report.save_table(report.table_generalization_gap(cfg, e6), tables, "table10_clockfree_generalization_gap")
    report.save_table(report.table_clockfree_encoding(cfg, e6), tables, "table11_clockfree_encoding")
    report.save_table(report.table_clock_effect(cfg, e1, e6), tables, "table12_clock_effect")
    report.save_table(report.table_merged_flood(cfg, e1, e6), tables, "table13_merged_flood")
if is_smoke:
    (tables / "GENERATED_DATA_NOT_FOR_PAPER.txt").write_text("These tables come from generated test data.\n", encoding="utf-8")

for dataset, stem, width in (("wustl", "fig4_confusion_wustl", 3.4), ("ciciomt2024", "fig5_confusion_ciciomt2024", 5.2)):
    runs = e1.get(dataset, {}).get("proposed", {})
    if runs:
        matrices = [np.array(r["test"]["confusion_matrix"]) for r in runs.values()]
        figures.confusion_figure(matrices, next(iter(runs.values()))["class_names"], plots, stem, width, is_smoke)

runs = e6.get("ciciomt2024", {}).get("proposed", {}) if e6 else {}
if runs:
    matrices = [np.array(r["test"]["confusion_matrix"]) for r in runs.values()]
    figures.confusion_figure(matrices, next(iter(runs.values()))["class_names"], plots, "figS_confusion_ciciomt2024_without_iat", 5.2, is_smoke)

proposed = e3.get("wustl", {}).get("proposed", {})
if proposed:
    first = proposed[min(proposed)]
    figures.reconstruction_figure(first["trace"], plots, "fig6_reconstruction", is_smoke)

panels = report.figure_detection_panels(cfg, e1)
if panels:
    figures.detection_comparison_figure(panels, plots, "figS_detection_comparison", is_smoke)

labels, mean, sd, deltas = report.figure_ablation_data(cfg, e1, e2)
if labels:
    figures.ablation_figure(labels, mean, sd, deltas, plots, "figS_ablation", is_smoke)

groups, mean_guess = report.figure_transmission_groups(cfg, e3)
if groups:
    figures.transmission_rmse_figure(groups, mean_guess, plots, "figS_transmission_rmse", is_smoke)

encoding = report.figure_encoding_data(cfg, e1, e2, e5)
if encoding:
    figures.encoding_figure(encoding, plots, "figS_encoding_details", is_smoke)

clock = report.figure_clock_data(cfg, e1, e2, e5, e6)
if clock:
    figures.clock_figure(clock, plots, "fig2_clock_and_encoding", is_smoke)

paths = report.figure_latency_paths(e4)
if paths:
    figures.latency_breakdown_figure(paths, plots, "figS_latency_breakdown", is_smoke)

print("Report written to", results)
