
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# SUBTYPE-SPECIFIC LESION VOLUME ANALYSIS
# MBH-Seg25 | V2 U-Net | Held-out test set
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

VOLUME_CSV = (
    ROOT / "results" / "segmentation"
    / "v2_test_reference_volumes.csv"
)

METRICS_CSV = (
    ROOT / "results" / "segmentation"
    / "small_unet_v2_resumed_test_case_metrics.csv"
)

OUTPUT_DIR = ROOT / "results" / "segmentation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUBTYPES = {
    "epidural": "epidural_volume_ml",
    "intraparenchymal": "intraparenchymal_volume_ml",
    "intraventricular": "intraventricular_volume_ml",
    "subarachnoid": "subarachnoid_volume_ml",
    "subdural": "subdural_volume_ml",
}

BINS = [0, 1, 5, 20, np.inf]
BIN_LABELS = ["<1 mL", "1-5 mL", "5-20 mL", ">=20 mL"]


def main():

    print("=" * 70)
    print("SUBTYPE-SPECIFIC LESION VOLUME ANALYSIS")
    print("=" * 70)

    volumes = pd.read_csv(VOLUME_CSV)
    metrics = pd.read_csv(METRICS_CSV)

    results = []

    for subtype, volume_column in SUBTYPES.items():

        print(f"\nProcessing: {subtype.upper()}")

        # Keep only cases with a reference lesion of this subtype.
        subtype_volumes = volumes[
            volumes[volume_column] > 0
        ][["case_id", volume_column]].copy()

        # Match the corresponding subtype evaluation metrics.
        subtype_metrics = metrics[
            metrics["class"] == subtype
        ].copy()

        merged = subtype_metrics.merge(
            subtype_volumes,
            on="case_id",
            how="inner",
            validate="one_to_one",
        )

        if merged.empty:
            print("No positive reference cases.")
            continue

        merged["volume_group"] = pd.cut(
            merged[volume_column],
            bins=BINS,
            labels=BIN_LABELS,
            right=False,
            include_lowest=True,
        )

        # Aggregate voxel-level counts within each subtype volume group.
        for group_name in BIN_LABELS:

            group = merged[
                merged["volume_group"] == group_name
            ]

            if group.empty:
                continue

            tp = int(group["TP"].sum())
            fp = int(group["FP"].sum())
            fn = int(group["FN"].sum())

            dice_denominator = 2 * tp + fp + fn

            dice = (
                2 * tp / dice_denominator
                if dice_denominator > 0 else np.nan
            )

            sensitivity = (
                tp / (tp + fn)
                if tp + fn > 0 else np.nan
            )

            precision = (
                tp / (tp + fp)
                if tp + fp > 0 else np.nan
            )

            results.append({
                "subtype": subtype,
                "volume_group": group_name,
                "cases": group["case_id"].nunique(),
                "mean_reference_volume_ml":
                    group[volume_column].mean(),
                "median_reference_volume_ml":
                    group[volume_column].median(),
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "Dice": dice,
                "Sensitivity": sensitivity,
                "Precision": precision,
            })

    result_df = pd.DataFrame(results)

    output_path = (
        OUTPUT_DIR / "v2_subtype_specific_volume_metrics.csv"
    )

    result_df.to_csv(output_path, index=False)

    print("\n" + "=" * 70)
    print("SUBTYPE-SPECIFIC RESULTS")
    print("=" * 70)

    if not result_df.empty:
        print(
            result_df.to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

    print("\nSaved:", output_path)
    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()
