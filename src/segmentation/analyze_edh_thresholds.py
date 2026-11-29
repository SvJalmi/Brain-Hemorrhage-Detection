
from pathlib import Path
import csv
import numpy as np
import nibabel as nib

ROOT = Path(__file__).resolve().parents[2]

PROB_DIR = ROOT / "results/segmentation/nnunet_fold0_probabilities"
GT_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/labelsTr"
OUTPUT = ROOT / "results/segmentation/nnunet_error_analysis/edh_threshold_analysis.csv"

THRESHOLDS = [0.01, 0.025, 0.05, 0.10, 0.20]

def main():
    results = []

    for threshold in THRESHOLDS:
        total_tp = 0
        total_fp = 0
        total_fn = 0

        for path in sorted(PROB_DIR.glob("*.npz")):
            case_id = path.stem
            gt_path = GT_DIR / f"{case_id}.nii.gz"

            gt = np.asarray(nib.load(str(gt_path)).dataobj)
            gt_edh = (gt == 1).transpose(2, 1, 0)

            with np.load(path) as archive:
                probabilities = archive["probabilities"]
                edh_probability = probabilities[1]

                if edh_probability.shape != gt_edh.shape:
                    raise ValueError(
                        f"Shape mismatch for {case_id}: "
                        f"{edh_probability.shape} vs {gt_edh.shape}"
                    )

                pred_edh = edh_probability >= threshold

            tp = int(np.count_nonzero(pred_edh & gt_edh))
            fp = int(np.count_nonzero(pred_edh & ~gt_edh))
            fn = int(np.count_nonzero(~pred_edh & gt_edh))

            total_tp += tp
            total_fp += fp
            total_fn += fn

        dice = (
            2 * total_tp / (2 * total_tp + total_fp + total_fn)
            if (2 * total_tp + total_fp + total_fn) else 0.0
        )
        sensitivity = (
            total_tp / (total_tp + total_fn)
            if (total_tp + total_fn) else 0.0
        )
        precision = (
            total_tp / (total_tp + total_fp)
            if (total_tp + total_fp) else 0.0
        )

        results.append({
            "threshold": threshold,
            "TP": total_tp,
            "FP": total_fp,
            "FN": total_fn,
            "Dice": dice,
            "Sensitivity": sensitivity,
            "Precision": precision
        })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print("\nEDH PROBABILITY THRESHOLD ANALYSIS")
    print("-" * 85)
    print(
        f"{'Threshold':<12}{'TP':>12}{'FP':>12}"
        f"{'FN':>12}{'Dice':>12}{'Sensitivity':>14}{'Precision':>12}"
    )

    for row in results:
        print(
            f"{row['threshold']:<12.3f}"
            f"{row['TP']:>12,}{row['FP']:>12,}{row['FN']:>12,}"
            f"{row['Dice']:>12.4f}"
            f"{row['Sensitivity']:>14.4f}"
            f"{row['Precision']:>12.4f}"
        )

    print("\nSaved:", OUTPUT)

if __name__ == "__main__":
    main()
