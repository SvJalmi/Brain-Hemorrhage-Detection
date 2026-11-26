
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)

# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "results" / "classification" / "c1_c2_probabilities"

OUT_DIR = ROOT / "results" / "classification" / "roc_pr_analysis"

OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "epidural",
    "subdural",
    "subarachnoid",
    "intraparenchymal",
    "intraventricular",
]

DISPLAY_NAMES = {
    "epidural": "EDH",
    "subdural": "SDH",
    "subarachnoid": "SAH",
    "intraparenchymal": "IPH",
    "intraventricular": "IVH",
}

MODEL_FILES = {
    "C1 - Frozen": "C1_test_probabilities.npz",
    "C2 - Fine-tuned": "C2_test_probabilities.npz",
}

# --------------------------------------------------
# LOAD AND VALIDATE PROBABILITIES
# --------------------------------------------------

data = {}

for model_name, filename in MODEL_FILES.items():

    file_path = INPUT_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    loaded = np.load(file_path)

    y_true = loaded["y_true"]
    y_prob = loaded["y_prob"]

    if y_true.shape != y_prob.shape:
        raise ValueError(f"Shape mismatch for {model_name}")

    if y_true.shape[1] != len(CLASS_NAMES):
        raise ValueError(f"Unexpected class count for {model_name}")

    data[model_name] = {
        "y_true": y_true,
        "y_prob": y_prob,
    }

if not np.array_equal(
    data["C1 - Frozen"]["y_true"],
    data["C2 - Fine-tuned"]["y_true"],
):
    raise ValueError("C1 and C2 ground-truth labels do not match.")

y_true = data["C1 - Frozen"]["y_true"]

print("Loaded test probabilities successfully.")
print("Test samples:", len(y_true))
print("Subtypes:", len(CLASS_NAMES))

# --------------------------------------------------
# CALCULATE SUBTYPE ROC AND PR METRICS
# --------------------------------------------------

metric_rows = []
curve_data = {}

for model_name, values in data.items():

    model_true = values["y_true"]
    model_prob = values["y_prob"]

    curve_data[model_name] = {
        "roc": [],
        "pr": [],
    }

    for i, class_name in enumerate(CLASS_NAMES):

        fpr, tpr, _ = roc_curve(
            model_true[:, i],
            model_prob[:, i],
        )

        roc_auc = auc(fpr, tpr)

        precision, recall, _ = precision_recall_curve(
            model_true[:, i],
            model_prob[:, i],
        )

        ap = average_precision_score(
            model_true[:, i],
            model_prob[:, i],
        )

        curve_data[model_name]["roc"].append(
            (fpr, tpr, roc_auc)
        )

        curve_data[model_name]["pr"].append(
            (recall, precision, ap)
        )

        metric_rows.append({
            "model": model_name,
            "class": class_name,
            "AUROC": roc_auc,
            "AUPRC": ap,
            "positive_samples": int(model_true[:, i].sum()),
            "negative_samples": int(
                len(model_true) - model_true[:, i].sum()
            ),
        })

metrics_df = pd.DataFrame(metric_rows)

metrics_df.to_csv(
    OUT_DIR / "subtype_roc_pr_metrics.csv",
    index=False,
)

# --------------------------------------------------
# PLOT 1: COMBINED SUBTYPE ROC CURVES
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 3,
    figsize=(17, 10),
)

axes = axes.flatten()

for i, class_name in enumerate(CLASS_NAMES):

    ax = axes[i]

    for model_name in MODEL_FILES:

        fpr, tpr, roc_auc = (
            curve_data[model_name]["roc"][i]
        )

        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{model_name} (AUC={roc_auc:.3f})",
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier",
    )

    ax.set_title(DISPLAY_NAMES[class_name] + " ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

axes[5].axis("off")

fig.suptitle(
    "Subtype-wise ROC Curves: C1 vs C2",
    fontsize=17,
)

fig.tight_layout(rect=[0, 0, 1, 0.95])

fig.savefig(
    OUT_DIR / "combined_subtype_roc_curves.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

# --------------------------------------------------
# PLOT 2: COMBINED SUBTYPE PRECISION-RECALL CURVES
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 3,
    figsize=(17, 10),
)

axes = axes.flatten()

for i, class_name in enumerate(CLASS_NAMES):

    ax = axes[i]

    prevalence = y_true[:, i].mean()

    for model_name in MODEL_FILES:

        recall, precision, ap = (
            curve_data[model_name]["pr"][i]
        )

        ax.plot(
            recall,
            precision,
            linewidth=2,
            label=f"{model_name} (AP={ap:.3f})",
        )

    ax.axhline(
        prevalence,
        linestyle="--",
        label=f"Prevalence={prevalence:.3f}",
    )

    ax.set_title(DISPLAY_NAMES[class_name] + " PR Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

axes[5].axis("off")

fig.suptitle(
    "Subtype-wise Precision-Recall Curves: C1 vs C2",
    fontsize=17,
)

fig.tight_layout(rect=[0, 0, 1, 0.95])

fig.savefig(
    OUT_DIR / "combined_subtype_pr_curves.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

# --------------------------------------------------
# PLOT 3: MACRO ROC COMPARISON
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 7))

for model_name, values in data.items():

    model_true = values["y_true"]
    model_prob = values["y_prob"]

    fpr, tpr, _ = roc_curve(
        model_true.ravel(),
        model_prob.ravel(),
    )

    micro_auc = auc(fpr, tpr)

    ax.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{model_name} (Micro-AUROC={micro_auc:.3f})",
    )

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random classifier",
)

ax.set_title("Micro-Averaged ROC Curve: C1 vs C2")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.03)
ax.grid(alpha=0.3)
ax.legend()

fig.tight_layout()

fig.savefig(
    OUT_DIR / "micro_average_roc_comparison.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

# --------------------------------------------------
# PLOT 4: MICRO-AVERAGED PRECISION-RECALL
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 7))

for model_name, values in data.items():

    model_true = values["y_true"]
    model_prob = values["y_prob"]

    precision, recall, _ = precision_recall_curve(
        model_true.ravel(),
        model_prob.ravel(),
    )

    ap = average_precision_score(
        model_true,
        model_prob,
        average="micro",
    )

    ax.plot(
        recall,
        precision,
        linewidth=2,
        label=f"{model_name} (Micro-AP={ap:.3f})",
    )

prevalence = y_true.mean()

ax.axhline(
    prevalence,
    linestyle="--",
    label=f"Overall prevalence={prevalence:.3f}",
)

ax.set_title("Micro-Averaged Precision-Recall Curve: C1 vs C2")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.03)
ax.grid(alpha=0.3)
ax.legend()

fig.tight_layout()

fig.savefig(
    OUT_DIR / "micro_average_pr_comparison.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

# --------------------------------------------------
# PRINT RESULTS
# --------------------------------------------------

print("\nSUBTYPE-WISE ROC AND PR RESULTS")
print("=" * 65)

print(
    metrics_df.round(4).to_string(index=False)
)

print("\nMACRO AVERAGE METRICS")

summary = (
    metrics_df.groupby("model")[["AUROC", "AUPRC"]]
    .mean()
)

print(summary.round(4).to_string())

print("\nOUTPUT FILES")

for file in sorted(OUT_DIR.glob("*")):
    print(file.name)

print("\nROC AND PR ANALYSIS COMPLETED.")
