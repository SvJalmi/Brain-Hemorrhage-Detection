
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


# ============================================================
# SMALL-LESION SENSITIVITY ANALYSIS
# MBH-Seg25 | V2 U-Net | Held-out test set
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SPLIT_CSV = (
    ROOT / "preprocessing" / "segmentation"
    / "mbh_seg25_split.csv"
)

METRICS_CSV = (
    ROOT / "results" / "segmentation"
    / "small_unet_v2_resumed_test_case_metrics.csv"
)

OUTPUT_DIR = ROOT / "results" / "segmentation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Original annotation label mapping
CLASS_NAMES = {
    1: "epidural",
    2: "intraparenchymal",
    3: "intraventricular",
    4: "subarachnoid",
    5: "subdural",
}

VOLUME_BINS = [0, 1, 5, 20, np.inf]
VOLUME_LABELS = ["<1 mL", "1-5 mL", "5-20 mL", ">=20 mL"]


def main():

    print("=" * 65)
    print("SMALL-LESION SENSITIVITY ANALYSIS")
    print("=" * 65)

    # Load the held-out test split
    split = pd.read_csv(SPLIT_CSV)
    test = split[split["split"].str.strip() == "test"].copy()

    # Load existing model evaluation counts
    metrics = pd.read_csv(METRICS_CSV)

    print("Test cases:", len(test))
    print("Metric rows:", len(metrics))

    volume_records = []

    # Calculate original 3D subtype volumes
    for _, row in test.iterrows():

        case_id = row["case_id"]
        mask_path = Path(row["annot_3_path"])

        if not mask_path.exists():
            raise FileNotFoundError(
                f"Annotation missing: {mask_path}"
            )

        nii = nib.load(str(mask_path))
        mask = np.rint(
            nii.get_fdata(dtype=np.float32)
        ).astype(np.int16)

        voxel_volume_mm3 = float(
            np.prod(nii.header.get_zooms()[:3])
        )

        voxel_volume_ml = voxel_volume_mm3 / 1000.0

        record = {
            "case_id": case_id,
            "voxel_volume_mm3": voxel_volume_mm3,
        }

        total_voxels = 0

        for label_id, class_name in CLASS_NAMES.items():

            voxel_count = int(np.count_nonzero(mask == label_id))
            volume_ml = voxel_count * voxel_volume_ml

            record[f"{class_name}_voxels"] = voxel_count
            record[f"{class_name}_volume_ml"] = volume_ml

            total_voxels += voxel_count

        record["total_hemorrhage_voxels"] = total_voxels
        record["total_hemorrhage_volume_ml"] = (
            total_voxels * voxel_volume_ml
        )

        volume_records.append(record)

        print(
            f"Processed {case_id}: "
            f"{record['total_hemorrhage_volume_ml']:.3f} mL"
        )

    volumes = pd.DataFrame(volume_records)

    # Save per-case original reference volumes
    volume_path = (
        OUTPUT_DIR / "v2_test_reference_volumes.csv"
    )
    volumes.to_csv(volume_path, index=False)

    # Merge volumes with per-case model metrics
    combined = metrics.merge(
        volumes,
        on="case_id",
        how="left",
        validate="many_to_one",
    )

    if combined["total_hemorrhage_volume_ml"].isna().any():
        raise RuntimeError("Some test cases have missing volume data.")

    # Group each case using total reference hemorrhage volume
    combined["volume_group"] = pd.cut(
        combined["total_hemorrhage_volume_ml"],
        bins=VOLUME_BINS,
        labels=VOLUME_LABELS,
        right=False,
        include_lowest=True,
    )

    # Aggregate subtype metrics within each volume group
    group_records = []

    for (volume_group, class_name), group in combined.groupby(
        ["volume_group", "class"], observed=False
    ):

        tp = int(group["TP"].sum())
        fp = int(group["FP"].sum())
        fn = int(group["FN"].sum())

        denominator = 2 * tp + fp + fn
        dice = (
            2 * tp / denominator
            if denominator > 0 else np.nan
        )

        sensitivity = (
            tp / (tp + fn)
            if (tp + fn) > 0 else np.nan
        )

        precision = (
            tp / (tp + fp)
            if (tp + fp) > 0 else np.nan
        )

        group_records.append({
            "volume_group": str(volume_group),
            "class": class_name,
            "cases": group["case_id"].nunique(),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Dice": dice,
            "Sensitivity": sensitivity,
            "Precision": precision,
        })

    grouped = pd.DataFrame(group_records)

    # Save detailed subtype-wise grouped metrics
    grouped_path = (
        OUTPUT_DIR / "v2_small_lesion_sensitivity_by_volume.csv"
    )
    grouped.to_csv(grouped_path, index=False)

    # Case-level total volume and subtype metrics
    case_path = (
        OUTPUT_DIR / "v2_test_case_volume_and_metrics.csv"
    )
    combined.to_csv(case_path, index=False)

    print("\n" + "=" * 65)
    print("REFERENCE VOLUME GROUP COUNTS")
    print("=" * 65)

    case_groups = volumes[
        ["case_id", "total_hemorrhage_volume_ml"]
    ].copy()

    case_groups["volume_group"] = pd.cut(
        case_groups["total_hemorrhage_volume_ml"],
        bins=VOLUME_BINS,
        labels=VOLUME_LABELS,
        right=False,
        include_lowest=True,
    )

    print(
        case_groups.groupby(
            "volume_group", observed=False
        ).size().to_string()
    )

    print("\n" + "=" * 65)
    print("SUBTYPE-WISE SENSITIVITY BY VOLUME GROUP")
    print("=" * 65)

    print(
        grouped[
            ["volume_group", "class", "cases",
             "Dice", "Sensitivity", "Precision"]
        ].to_string(index=False)
    )

    print("\nSaved outputs:")
    print(volume_path)
    print(grouped_path)
    print(case_path)

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
