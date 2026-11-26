
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# V2 U-NET SEGMENTATION ERROR ANALYSIS
# MBH-Seg25 | Held-out test set
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

METRICS_CSV = (
    ROOT / "results" / "segmentation"
    / "small_unet_v2_resumed_test_case_metrics.csv"
)

OUTPUT_DIR = ROOT / "results" / "segmentation"
PLOT_DIR = OUTPUT_DIR / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(METRICS_CSV)

SUBTYPES = [
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
]


# ============================================================
# 1. AGGREGATE SUBTYPE ERROR COUNTS
# ============================================================

summary = []

for subtype in SUBTYPES:

    data = df[df["class"] == subtype]

    tp = int(data["TP"].sum())
    fp = int(data["FP"].sum())
    fn = int(data["FN"].sum())

    dice = (
        2 * tp / (2 * tp + fp + fn)
        if (2 * tp + fp + fn) > 0 else np.nan
    )

    sensitivity = (
        tp / (tp + fn)
        if tp + fn > 0 else np.nan
    )

    precision = (
        tp / (tp + fp)
        if tp + fp > 0 else np.nan
    )

    summary.append({
        "subtype": subtype,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Dice": dice,
        "Sensitivity": sensitivity,
        "Precision": precision,
    })

summary_df = pd.DataFrame(summary)

summary_path = (
    OUTPUT_DIR / "v2_test_subtype_error_summary.csv"
)

summary_df.to_csv(summary_path, index=False)


# ============================================================
# 2. CASE-LEVEL ERROR ANALYSIS
# ============================================================

case_summary = []

for case_id, group in df.groupby("case_id"):

    total_tp = int(group["TP"].sum())
    total_fp = int(group["FP"].sum())
    total_fn = int(group["FN"].sum())

    reference_positive = int((group["TP"] + group["FN"]).sum())

    case_dice = (
        2 * total_tp / (2 * total_tp + total_fp + total_fn)
        if (2 * total_tp + total_fp + total_fn) > 0
        else np.nan
    )

    missed_subtypes = group.loc[
        (group["TP"] == 0) & (group["FN"] > 0),
        "class"
    ].tolist()

    false_positive_subtypes = group.loc[
        (group["TP"] == 0) & (group["FP"] > 0),
        "class"
    ].tolist()

    case_summary.append({
        "case_id": case_id,
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "reference_positive_voxels": reference_positive,
        "overall_case_dice": case_dice,
        "complete_subtype_misses": "; ".join(missed_subtypes),
        "false_positive_only_subtypes": "; ".join(
            false_positive_subtypes
        ),
    })

case_df = pd.DataFrame(case_summary)

case_path = (
    OUTPUT_DIR / "v2_test_case_error_summary.csv"
)

case_df.to_csv(case_path, index=False)


# ============================================================
# 3. COMPLETE SUBTYPE MISSES
# ============================================================

complete_misses = df[
    (df["TP"] == 0) & (df["FN"] > 0)
].copy()

complete_miss_path = (
    OUTPUT_DIR / "v2_complete_subtype_misses.csv"
)

complete_misses.to_csv(complete_miss_path, index=False)


# ============================================================
# 4. SUBTYPE ERROR COUNT PLOT
# ============================================================

x = np.arange(len(SUBTYPES))
width = 0.25

fig, ax = plt.subplots(figsize=(11, 6))

ax.bar(
    x - width,
    summary_df["TP"],
    width,
    label="True Positive",
)

ax.bar(
    x,
    summary_df["FP"],
    width,
    label="False Positive",
)

ax.bar(
    x + width,
    summary_df["FN"],
    width,
    label="False Negative",
)

ax.set_xticks(x)
ax.set_xticklabels(
    [s.title() for s in SUBTYPES],
    rotation=15,
)

ax.set_ylabel("Voxel Count")
ax.set_title(
    "V2 U-Net: Subtype-wise Segmentation Error Counts",
    fontweight="bold",
)

ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

error_plot = PLOT_DIR / "v2_subtype_error_counts.png"
fig.savefig(error_plot, dpi=300, bbox_inches="tight")
plt.close(fig)


# ============================================================
# 5. CASE-LEVEL PERFORMANCE PLOT
# ============================================================

ordered = case_df.sort_values(
    "overall_case_dice",
    ascending=True,
)

fig, ax = plt.subplots(figsize=(12, 7))

ax.barh(
    range(len(ordered)),
    ordered["overall_case_dice"],
)

ax.set_yticks(range(len(ordered)))
ax.set_yticklabels(ordered["case_id"], fontsize=7)

ax.set_xlabel("Case-level Pooled Dice")
ax.set_title(
    "V2 U-Net: Held-Out Test Case Performance",
    fontweight="bold",
)

ax.set_xlim(0, 1)
ax.grid(axis="x", alpha=0.3)

fig.tight_layout()

case_plot = PLOT_DIR / "v2_test_case_dice.png"
fig.savefig(case_plot, dpi=300, bbox_inches="tight")
plt.close(fig)


# ============================================================
# 6. PRINT RESULTS
# ============================================================

print("\n" + "=" * 70)
print("SUBTYPE-WISE ERROR SUMMARY")
print("=" * 70)

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

print("\n" + "=" * 70)
print("COMPLETE SUBTYPE MISSES")
print("=" * 70)

print(
    complete_misses[
        ["case_id", "class", "TP", "FP", "FN"]
    ].to_string(index=False)
)

print("\n" + "=" * 70)
print("LOWEST CASE-LEVEL DICE")
print("=" * 70)

print(
    ordered[
        ["case_id", "overall_case_dice", "FP", "FN"]
    ].head(10).to_string(index=False)
)

print("\nSaved files:")
print(summary_path)
print(case_path)
print(complete_miss_path)
print(error_plot)
print(case_plot)

print("\nSegmentation error analysis completed.")
