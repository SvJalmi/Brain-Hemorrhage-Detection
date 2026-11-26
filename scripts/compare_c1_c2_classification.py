
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

C1_DIR = ROOT / "results" / "classification" / "c1_frozen_test"
C2_DIR = ROOT / "results" / "classification" / "c2_full_finetune_test"
OUT_DIR = ROOT / "results" / "classification" / "c1_c2_comparison"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD TEST METRICS
# --------------------------------------------------

c1_overall = pd.read_csv(C1_DIR / "overall_metrics.csv")
c2_overall = pd.read_csv(C2_DIR / "overall_metrics.csv")

c1_classes = pd.read_csv(C1_DIR / "per_class_metrics.csv")
c2_classes = pd.read_csv(C2_DIR / "per_class_metrics.csv")

# Use only C1 default threshold = 0.5
c1_overall = c1_overall[
    c1_overall["setting"] == "default_0.5"
].copy()

c1_classes = c1_classes[
    c1_classes["setting"] == "default_0.5"
].copy()

if len(c1_overall) != 1:
    raise ValueError("Expected exactly one C1 default_0.5 overall row.")

if len(c2_overall) != 1:
    raise ValueError("Expected exactly one C2 overall row.")

if len(c1_classes) != 5 or len(c2_classes) != 5:
    raise ValueError("Expected five subtype rows for both models.")

# --------------------------------------------------
# OVERALL METRIC COMPARISON
# --------------------------------------------------

overall_metrics = [
    "macro_f1",
    "micro_f1",
    "macro_precision",
    "macro_sensitivity",
    "macro_specificity",
    "macro_auroc",
    "macro_auprc",
]

overall_rows = []

for metric in overall_metrics:
    overall_rows.append({
        "metric": metric,
        "C1_frozen": float(c1_overall.iloc[0][metric]),
        "C2_finetuned": float(c2_overall.iloc[0][metric]),
    })

overall_comparison = pd.DataFrame(overall_rows)

overall_comparison["absolute_improvement"] = (
    overall_comparison["C2_finetuned"]
    - overall_comparison["C1_frozen"]
)

overall_comparison.to_csv(
    OUT_DIR / "overall_comparison.csv", index=False
)

# --------------------------------------------------
# PER-SUBTYPE COMPARISON
# --------------------------------------------------

metrics = [
    "f1",
    "precision",
    "sensitivity",
    "specificity",
    "auroc",
    "auprc",
]

class_comparison = c1_classes[
    ["class"] + metrics
].merge(
    c2_classes[["class"] + metrics],
    on="class",
    how="inner",
    suffixes=("_C1", "_C2"),
    validate="one_to_one",
)

if len(class_comparison) != 5:
    raise ValueError("C1 and C2 class labels did not match.")

# Keep class order consistent
class_order = [
    "epidural",
    "subdural",
    "subarachnoid",
    "intraparenchymal",
    "intraventricular",
]

class_comparison["class"] = pd.Categorical(
    class_comparison["class"],
    categories=class_order,
    ordered=True,
)

class_comparison = class_comparison.sort_values("class")

for metric in metrics:
    class_comparison[f"{metric}_improvement"] = (
        class_comparison[f"{metric}_C2"]
        - class_comparison[f"{metric}_C1"]
    )

class_comparison.to_csv(
    OUT_DIR / "per_class_comparison.csv", index=False
)

# --------------------------------------------------
# PLOT 1: OVERALL METRIC COMPARISON
# --------------------------------------------------

x = np.arange(len(overall_metrics))
width = 0.36

fig, ax = plt.subplots(figsize=(12, 6))

ax.bar(
    x - width / 2,
    overall_comparison["C1_frozen"],
    width,
    label="C1 - Frozen",
)

ax.bar(
    x + width / 2,
    overall_comparison["C2_finetuned"],
    width,
    label="C2 - Fine-tuned",
)

ax.set_ylabel("Score")
ax.set_title("Overall Classification Performance: C1 vs C2")
ax.set_xticks(x)
ax.set_xticklabels(
    [
        "Macro F1",
        "Micro F1",
        "Macro Precision",
        "Macro Sensitivity",
        "Macro Specificity",
        "Macro AUROC",
        "Macro AUPRC",
    ],
    rotation=25,
    ha="right",
)
ax.set_ylim(0, 1.05)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

fig.tight_layout()
fig.savefig(
    OUT_DIR / "overall_metric_comparison.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)

# --------------------------------------------------
# PLOT 2: PER-SUBTYPE F1 COMPARISON
# --------------------------------------------------

labels = [
    "EDH",
    "SDH",
    "SAH",
    "IPH",
    "IVH",
]

x = np.arange(len(labels))

fig, ax = plt.subplots(figsize=(9, 6))

ax.bar(
    x - width / 2,
    class_comparison["f1_C1"],
    width,
    label="C1 - Frozen",
)

ax.bar(
    x + width / 2,
    class_comparison["f1_C2"],
    width,
    label="C2 - Fine-tuned",
)

ax.set_ylabel("F1-score")
ax.set_title("Subtype-wise F1-score: C1 vs C2")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 1.05)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

fig.tight_layout()
fig.savefig(
    OUT_DIR / "subtype_f1_comparison.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)

# --------------------------------------------------
# PLOT 3: PER-SUBTYPE AUROC COMPARISON
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 6))

ax.bar(
    x - width / 2,
    class_comparison["auroc_C1"],
    width,
    label="C1 - Frozen",
)

ax.bar(
    x + width / 2,
    class_comparison["auroc_C2"],
    width,
    label="C2 - Fine-tuned",
)

ax.set_ylabel("AUROC")
ax.set_title("Subtype-wise AUROC: C1 vs C2")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 1.05)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

fig.tight_layout()
fig.savefig(
    OUT_DIR / "subtype_auroc_comparison.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)

# --------------------------------------------------
# PRINT SUMMARY
# --------------------------------------------------

print("\nC1 vs C2 CLASSIFICATION COMPARISON")
print("=" * 55)

print("\nOVERALL METRICS")
print(overall_comparison.round(4).to_string(index=False))

print("\nPER-SUBTYPE METRICS")
print(
    class_comparison[
        ["class", "f1_C1", "f1_C2", "auroc_C1", "auroc_C2"]
    ].round(4).to_string(index=False)
)

print("\nCOMPARISON FILES SAVED:")
for file in sorted(OUT_DIR.iterdir()):
    print(file.name)

print("\nComparison completed successfully.")
