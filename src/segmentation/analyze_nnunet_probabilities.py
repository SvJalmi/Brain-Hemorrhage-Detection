
from pathlib import Path
import csv

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

PROB_DIR = ROOT / "results/segmentation/nnunet_fold0_probabilities"
GT_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/labelsTr"
OUTPUT_DIR = ROOT / "results/segmentation/nnunet_error_analysis"

CLASSES = {
    1: "epidural",
    2: "intraparenchymal",
    3: "intraventricular",
    4: "subarachnoid",
    5: "subdural",
}

THRESHOLDS = [0.10, 0.20, 0.30, 0.40, 0.50]


def main():
    case_files = sorted(PROB_DIR.glob("*.npz"))

    if not case_files:
        raise FileNotFoundError(f"No probability files in {PROB_DIR}")

    rows = []

    print("Probability analysis cases:", len(case_files))

    for index, prob_path in enumerate(case_files, start=1):
        case_id = prob_path.stem
        gt_path = GT_DIR / f"{case_id}.nii.gz"

        if not gt_path.exists():
            raise FileNotFoundError(gt_path)

        gt_img = nib.load(str(gt_path))
        gt = np.asarray(gt_img.dataobj)

        with np.load(prob_path) as archive:
            probabilities = archive["probabilities"]

            if probabilities.ndim != 4 or probabilities.shape[0] != 6:
                raise ValueError(
                    f"Unexpected probability shape for {case_id}: "
                    f"{probabilities.shape}"
                )

            # Probability layout: (class, z, y, x)
            # Ground-truth layout: (x, y, z)
            if probabilities.shape[1:] != gt.shape[::-1]:
                raise ValueError(
                    f"Shape mismatch for {case_id}: "
                    f"probability={probabilities.shape}, GT={gt.shape}"
                )

            for label, class_name in CLASSES.items():
                # Convert this class probability to (x, y, z).
                prob = probabilities[label].transpose(2, 1, 0)

                positive = gt == label
                negative = ~positive

                gt_count = int(positive.sum())

                if gt_count:
                    positive_values = prob[positive]

                    mean_gt = float(np.mean(positive_values))
                    median_gt = float(np.median(positive_values))
                    p90_gt = float(np.percentile(positive_values, 90))
                    max_gt = float(np.max(positive_values))
                else:
                    mean_gt = median_gt = p90_gt = max_gt = float("nan")

                # Maximum probability in locations without this class
                max_outside = float(np.max(prob[negative]))

                row = {
                    "case_id": case_id,
                    "class_name": class_name,
                    "gt_voxels": gt_count,
                    "mean_probability_on_gt": mean_gt,
                    "median_probability_on_gt": median_gt,
                    "p90_probability_on_gt": p90_gt,
                    "max_probability_on_gt": max_gt,
                    "max_probability_outside_gt": max_outside,
                }

                for threshold in THRESHOLDS:
                    row[f"gt_fraction_above_{threshold:.2f}"] = (
                        float(np.mean(positive_values >= threshold))
                        if gt_count else float("nan")
                    )

                rows.append(row)

        print(f"Analyzed {index}/{len(case_files)}: {case_id}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_csv = OUTPUT_DIR / "probability_confidence_analysis.csv"

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nCLASS-WISE PROBABILITY ANALYSIS")
    print("-" * 100)

    for label, class_name in CLASSES.items():
        class_rows = [
            r for r in rows if r["class_name"] == class_name
        ]

        positive_rows = [r for r in class_rows if r["gt_voxels"] > 0]

        mean_confidence = np.mean([
            r["mean_probability_on_gt"] for r in positive_rows
        ]) if positive_rows else float("nan")

        mean_p90 = np.mean([
            r["p90_probability_on_gt"] for r in positive_rows
        ]) if positive_rows else float("nan")

        print(
            f"{class_name:20s} "
            f"GT-positive cases={len(positive_rows):2d} "
            f"Mean GT probability={mean_confidence:.4f} "
            f"Mean GT P90={mean_p90:.4f}"
        )

    print("\nSaved:", output_csv)


if __name__ == "__main__":
    main()
