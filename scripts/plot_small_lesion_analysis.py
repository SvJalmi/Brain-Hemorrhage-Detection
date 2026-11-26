
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "results" / "segmentation"
    / "v2_small_lesion_sensitivity_by_volume.csv"
)

OUTPUT_DIR = ROOT / "results" / "segmentation" / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

volume_order = ["<1 mL", "1-5 mL", "5-20 mL", ">=20 mL"]

subtypes = [
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
]


def plot_metric(metric, title, ylabel, filename):

    fig, ax = plt.subplots(figsize=(10, 6))

    for subtype in subtypes:
        subset = (
            df[df["class"] == subtype]
            .set_index("volume_group")
            .reindex(volume_order)
        )

        values = subset[metric].values

        ax.plot(
            volume_order,
            values,
            marker="o",
            linewidth=2,
            markersize=6,
            label=subtype.replace("_", " ").title(),
        )

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Total Reference Hemorrhage Volume Group")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()

    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", path)


# Plot 1: Dice by volume group
plot_metric(
    "Dice",
    "V2 U-Net: Dice Across Reference Volume Groups",
    "Dice Score",
    "v2_dice_by_volume.png",
)

# Plot 2: Sensitivity by volume group
plot_metric(
    "Sensitivity",
    "V2 U-Net: Sensitivity Across Reference Volume Groups",
    "Sensitivity",
    "v2_sensitivity_by_volume.png",
)

# Plot 3: Number of cases in each volume group
case_volumes = pd.read_csv(
    ROOT / "results" / "segmentation"
    / "v2_test_reference_volumes.csv"
)

bins = [0, 1, 5, 20, float("inf")]
labels = volume_order

case_volumes["volume_group"] = pd.cut(
    case_volumes["total_hemorrhage_volume_ml"],
    bins=bins,
    labels=labels,
    right=False,
    include_lowest=True,
)

counts = (
    case_volumes["volume_group"]
    .value_counts(sort=False)
    .reindex(labels, fill_value=0)
)

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(counts.index.astype(str), counts.values)

ax.set_title(
    "Held-Out Test Cases by Reference Hemorrhage Volume",
    fontsize=13,
    fontweight="bold",
)
ax.set_xlabel("Total Reference Hemorrhage Volume")
ax.set_ylabel("Number of Test Cases")
ax.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, counts.values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        str(value),
        ha="center",
        va="bottom",
    )

fig.tight_layout()

path = OUTPUT_DIR / "v2_test_case_volume_distribution.png"
fig.savefig(path, dpi=300, bbox_inches="tight")
plt.close(fig)

print("Saved:", path)
print("\nAll three plots generated successfully.")
