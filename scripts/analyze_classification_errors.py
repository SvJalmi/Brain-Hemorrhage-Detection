
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "results" / "classification"
    / "confusion_matrices" / "confusion_matrix_counts.csv"
)

OUT_DIR = (
    ROOT / "results" / "classification"
    / "error_analysis"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD CONFUSION MATRIX COUNTS
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

required = [
    "model", "class", "TN", "FP", "FN", "TP"
]

if not set(required).issubset(df.columns):
    raise ValueError("Input CSV is missing required columns.")

# --------------------------------------------------
# CALCULATE ERROR METRICS
# --------------------------------------------------

results = []

for _, row in df.iterrows():

    tn = int(row["TN"])
    fp = int(row["FP"])
    fn = int(row["FN"])
    tp = int(row["TP"])

    sensitivity = tp / (tp + fn) if (tp + fn) else 0
    specificity = tn / (tn + fp) if (tn + fp) else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    f1 = (
        2 * precision * sensitivity / (precision + sensitivity)
        if (precision + sensitivity) else 0
    )

    fpr = fp / (fp + tn) if (fp + tn) else 0
    fnr = fn / (fn + tp) if (fn + tp) else 0

    results.append({
        "model": row["model"],
        "class": row["class"],
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "FPR": fpr,
        "FNR": fnr,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "F1": f1,
    })

metrics_df = pd.DataFrame(results)

# --------------------------------------------------
# SAVE INDIVIDUAL MODEL ERROR METRICS
# --------------------------------------------------

metrics_df.to_csv(
    OUT_DIR / "classification_error_metrics.csv",
    index=False,
)

# --------------------------------------------------
# CREATE C1 VS C2 COMPARISON
# --------------------------------------------------

c1 = metrics_df[
    metrics_df["model"] == "C1_Frozen"
].copy()

c2 = metrics_df[
    metrics_df["model"] == "C2_Finetuned"
].copy()

comparison = c1.merge(
    c2,
    on="class",
    suffixes=("_C1", "_C2"),
    validate="one_to_one",
)

class_order = [
    "epidural",
    "subdural",
    "subarachnoid",
    "intraparenchymal",
    "intraventricular",
]

comparison["class"] = pd.Categorical(
    comparison["class"],
    categories=class_order,
    ordered=True,
)

comparison = comparison.sort_values("class")

comparison.to_csv(
    OUT_DIR / "c1_c2_error_comparison.csv",
    index=False,
)

# --------------------------------------------------
# PLOT 1: FALSE POSITIVE RATE
# --------------------------------------------------

labels = ["EDH", "SDH", "SAH", "IPH", "IVH"]
x = np.arange(len(labels))
width = 0.36

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(
    x - width / 2,
    comparison["FPR_C1"],
    width,
    label="C1 - Frozen",
)

ax.bar(
    x + width / 2,
    comparison["FPR_C2"],
    width,
    label="C2 - Fine-tuned",
)

ax.set_title("Subtype-wise False Positive Rate: C1 vs C2")
ax.set_ylabel("False Positive Rate")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 1)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

fig.tight_layout()
fig.savefig(
    OUT_DIR / "false_positive_rate_comparison.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)

# --------------------------------------------------
# PLOT 2: FALSE NEGATIVE RATE
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(
    x - width / 2,
    comparison["FNR_C1"],
    width,
    label="C1 - Frozen",
)

ax.bar(
    x + width / 2,
    comparison["FNR_C2"],
    width,
    label="C2 - Fine-tuned",
)

ax.set_title("Subtype-wise False Negative Rate: C1 vs C2")
ax.set_ylabel("False Negative Rate")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 1)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

fig.tight_layout()
fig.savefig(
    OUT_DIR / "false_negative_rate_comparison.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)

# --------------------------------------------------
# PLOT 3: FALSE POSITIVE AND FALSE NEGATIVE COUNTS
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

axes[0].bar(
    x - width / 2,
    comparison["FP_C1"],
    width,
    label="C1 - Frozen",
)

axes[0].bar(
    x + width / 2,
    comparison["FP_C2"],
    width,
    label="C2 - Fine-tuned",
)

axes[0].set_title("False Positive Counts")
axes[0].set_ylabel("Number of Samples")
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels)
axes[0].legend()
axes[0].grid(axis="y", linestyle="--", alpha=0.4)

axes[1].bar(
    x - width / 2,
    comparison["FN_C1"],
    width,
    label="C1 - Frozen",
)

axes[1].bar(
    x + width / 2,
    comparison["FN_C2"],
    width,
    label="C2 - Fine-tuned",
)

axes[1].set_title("False Negative Counts")
axes[1].set_ylabel("Number of Samples")
axes[1].set_xticks(x)
axes[1].set_xticklabels(labels)
axes[1].legend()
axes[1].grid(axis="y", linestyle="--", alpha=0.4)

fig.suptitle("Classification Error Counts: C1 vs C2")
fig.tight_layout()

fig.savefig(
    OUT_DIR / "false_positive_negative_counts.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

# --------------------------------------------------
# PRINT RESULTS
# --------------------------------------------------

print("\nCLASSIFICATION ERROR ANALYSIS")
print("=" * 65)

print("\nSUBTYPE-WISE ERROR METRICS")

print(
    metrics_df[
        [
            "model", "class",
            "FPR", "FNR",
            "sensitivity", "specificity",
            "precision", "F1",
        ]
    ].round(4).to_string(index=False)
)

print("\nC1 VS C2 ERROR COMPARISON")

print(
    comparison[
        [
            "class",
            "FPR_C1", "FPR_C2",
            "FNR_C1", "FNR_C2",
            "FP_C1", "FP_C2",
            "FN_C1", "FN_C2",
        ]
    ].round(4).to_string(index=False)
)

print("\nOUTPUT FILES")

for file in sorted(OUT_DIR.iterdir()):
    print(file.name)

print("\nClassification error analysis completed.")
