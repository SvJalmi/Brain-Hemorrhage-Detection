
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# SUBTYPE-SPECIFIC LESION VOLUME PLOTS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "results" / "segmentation"
    / "v2_subtype_specific_volume_metrics.csv"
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
            df[df["subtype"] == subtype]
            .set_index("volume_group")
            .reindex(volume_order)
        )

        ax.plot(
            volume_order,
            subset[metric],
            marker="o",
            linewidth=2,
            markersize=6,
            label=subtype.replace("_", " ").title(),
        )

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Subtype-Specific Reference Lesion Volume")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()

    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", path)


# Dice plot
plot_metric(
    "Dice",
    "V2 U-Net: Dice by Subtype-Specific Lesion Volume",
    "Dice Score",
    "v2_subtype_dice_by_volume.png",
)

# Sensitivity plot
plot_metric(
    "Sensitivity",
    "V2 U-Net: Sensitivity by Subtype-Specific Lesion Volume",
    "Sensitivity",
    "v2_subtype_sensitivity_by_volume.png",
)

print("\nBoth subtype-specific plots generated successfully.")
