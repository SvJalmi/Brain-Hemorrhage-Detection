
from pathlib import Path
import csv
import numpy as np
import nibabel as nib
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score
)

ROOT = Path(__file__).resolve().parents[2]

GT_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/labelsTr"
PROB_DIR = ROOT / "results/segmentation/nnunet_fold0_probabilities"
OUTPUT = ROOT / "results/segmentation/nnunet_error_analysis/edh_roc_pr_analysis.csv"

MAX_PER_CASE_CLASS = 10000
RANDOM_SEED = 42
THRESHOLDS = [0.01, 0.025, 0.05, 0.10]

def sample_values(values, maximum, rng):
    if len(values) <= maximum:
        return values
    indices = rng.choice(len(values), maximum, replace=False)
    return values[indices]

def main():
    rng = np.random.default_rng(RANDOM_SEED)

    comparisons = {
        "EDH_vs_all_non_EDH": (1, [0, 2, 3, 4, 5]),
        "EDH_vs_background": (1, [0]),
        "EDH_vs_subdural": (1, [5]),
    }

    collected = {
        name: {"positive": [], "negative": []}
        for name in comparisons
    }

    for path in sorted(PROB_DIR.glob("*.npz")):
        case_id = path.stem
        gt = np.asarray(
            nib.load(str(GT_DIR / f"{case_id}.nii.gz")).dataobj
        )

        with np.load(path) as archive:
            probability = archive["probabilities"][1].transpose(2, 1, 0)

        if probability.shape != gt.shape:
            raise ValueError(f"Shape mismatch: {case_id}")

        for name, (positive_label, negative_labels) in comparisons.items():
            positive = probability[gt == positive_label]

            negative_mask = np.isin(gt, negative_labels)
            negative = probability[negative_mask]

            positive = sample_values(
                positive, MAX_PER_CASE_CLASS, rng
            )
            negative = sample_values(
                negative, MAX_PER_CASE_CLASS, rng
            )

            if positive.size:
                collected[name]["positive"].append(positive)

            if negative.size:
                collected[name]["negative"].append(negative)

    rows = []

    print("\nEDH ROC-AUC AND PRECISION-RECALL ANALYSIS")
    print("=" * 90)

    for name, groups in collected.items():
        positive = np.concatenate(groups["positive"])
        negative = np.concatenate(groups["negative"])

        y_true = np.concatenate([
            np.ones(len(positive), dtype=np.uint8),
            np.zeros(len(negative), dtype=np.uint8)
        ])
        scores = np.concatenate([positive, negative])

        auc = roc_auc_score(y_true, scores)
        ap = average_precision_score(y_true, scores)

        print(f"\n{name}")
        print("Sampled positive voxels:", f"{len(positive):,}")
        print("Sampled negative voxels:", f"{len(negative):,}")
        print(f"ROC-AUC: {auc:.4f}")
        print(f"Average Precision: {ap:.4f}")

        for threshold in THRESHOLDS:
            predicted = scores >= threshold

            precision = precision_score(
                y_true, predicted, zero_division=0
            )
            recall = recall_score(
                y_true, predicted, zero_division=0
            )

            print(
                f"Threshold {threshold:.3f}: "
                f"Precision={precision:.4f}, Recall={recall:.4f}"
            )

            rows.append({
                "comparison": name,
                "threshold": threshold,
                "roc_auc": auc,
                "average_precision": ap,
                "precision": precision,
                "recall": recall,
                "sampled_positive_voxels": len(positive),
                "sampled_negative_voxels": len(negative),
            })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nSaved:", OUTPUT)

if __name__ == "__main__":
    main()
