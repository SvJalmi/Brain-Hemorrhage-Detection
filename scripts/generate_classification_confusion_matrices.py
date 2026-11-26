
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

C1_FILE = (
    ROOT / "results" / "classification"
    / "c1_frozen_test" / "per_class_metrics.csv"
)

C2_FILE = (
    ROOT / "results" / "classification"
    / "c2_full_finetune_test" / "per_class_metrics.csv"
)

OUT_DIR = (
    ROOT / "results" / "classification"
    / "confusion_matrices"
)

C1_OUT = OUT_DIR / "C1_frozen"
C2_OUT = OUT_DIR / "C2_finetuned"

C1_OUT.mkdir(parents=True, exist_ok=True)
C2_OUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

c1 = pd.read_csv(C1_FILE)
c2 = pd.read_csv(C2_FILE)

# C1: retain only threshold 0.5
c1 = c1[c1["setting"] == "default_0.5"].copy()

# C2: retain threshold 0.5
c2 = c2[c2["threshold"] == 0.5].copy()

classes = [
    "epidural",
    "subdural",
    "subarachnoid",
    "intraparenchymal",
    "intraventricular",
]

display_names = {
    "epidural": "EDH",
    "subdural": "SDH",
    "subarachnoid": "SAH",
    "intraparenchymal": "IPH",
    "intraventricular": "IVH",
}

required = ["class", "tn", "fp", "fn", "tp"]

for name, df in [("C1", c1), ("C2", c2)]:
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")

    if len(df) != 5 or set(df["class"]) != set(classes):
        raise ValueError(f"{name} does not contain exactly five expected classes.")

# --------------------------------------------------
# EXTRACT COUNTS
# --------------------------------------------------

all_rows = []

def get_counts(df, class_name):
    row = df[df["class"] == class_name].iloc[0]

    return [
        int(row["tn"]),
        int(row["fp"]),
        int(row["fn"]),
        int(row["tp"]),
    ]


def make_matrix(df, class_name):
    tn, fp, fn, tp = get_counts(df, class_name)

    return np.array([
        [tn, fp],
        [fn, tp],
    ])


for model_name, df in [("C1_Frozen", c1), ("C2_Finetuned", c2)]:
    for class_name in classes:
        tn, fp, fn, tp = get_counts(df, class_name)

        all_rows.append({
            "model": model_name,
            "class": class_name,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
        })

counts_df = pd.DataFrame(all_rows)

counts_df.to_csv(
    OUT_DIR / "confusion_matrix_counts.csv",
    index=False,
)

# --------------------------------------------------
# FUNCTION: PLOT INDIVIDUAL MATRICES
# --------------------------------------------------

def plot_individual_matrices(df, model_name, output_dir):

    for class_name in classes:

        matrix = make_matrix(df, class_name)

        fig, ax = plt.subplots(figsize=(6, 5))

        image = ax.imshow(matrix, cmap="Blues")

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(["Negative", "Positive"])
        ax.set_yticklabels(["Negative", "Positive"])

        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

        ax.set_title(
            f"{display_names[class_name]} - {model_name}"
        )

        for i in range(2):
            for j in range(2):
                value = matrix[i, j]

                ax.text(
                    j, i, f"{value:,}",
                    ha="center",
                    va="center",
                    fontsize=12,
                    color="black",
                )

        fig.colorbar(image, ax=ax, label="Sample Count")

        fig.tight_layout()

        filename = (
            f"{display_names[class_name]}_confusion_matrix.png"
        )

        fig.savefig(
            output_dir / filename,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)


# --------------------------------------------------
# GENERATE 10 INDIVIDUAL MATRICES
# --------------------------------------------------

plot_individual_matrices(c1, "C1 Frozen", C1_OUT)
plot_individual_matrices(c2, "C2 Fine-tuned", C2_OUT)

# --------------------------------------------------
# COMBINED C1 VS C2 FIGURE
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 5,
    figsize=(20, 9),
)

for col, class_name in enumerate(classes):

    for row, (model_name, df) in enumerate([
        ("C1 - Frozen", c1),
        ("C2 - Fine-tuned", c2),
    ]):

        ax = axes[row, col]

        matrix = make_matrix(df, class_name)

        image = ax.imshow(matrix, cmap="Blues")

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(["Negative", "Positive"])
        ax.set_yticklabels(["Negative", "Positive"])

        ax.set_title(display_names[class_name])

        if col == 0:
            ax.set_ylabel(
                f"{model_name}\nActual Label"
            )
        else:
            ax.set_ylabel("Actual Label")

        ax.set_xlabel("Predicted Label")

        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i,
                    f"{matrix[i, j]:,}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="black",
                )

fig.suptitle(
    "Subtype-wise Confusion Matrices: C1 vs C2",
    fontsize=17,
)

fig.tight_layout(rect=[0, 0, 1, 0.94])

fig.savefig(
    OUT_DIR / "combined_C1_C2_confusion_matrices.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

# --------------------------------------------------
# PRINT SUMMARY
# --------------------------------------------------

print("\nCLASSIFICATION CONFUSION MATRIX ANALYSIS")
print("=" * 55)

print("\nCONFUSION MATRIX COUNTS")
print(counts_df.to_string(index=False))

print("\nOUTPUT FILES:")

for folder in [C1_OUT, C2_OUT]:
    print(f"\n{folder.name}:")
    for file in sorted(folder.glob("*.png")):
        print(file.name)

print("\nCombined comparison:")
print("combined_C1_C2_confusion_matrices.png")
print("confusion_matrix_counts.csv")

print("\nConfusion matrix generation completed successfully.")
