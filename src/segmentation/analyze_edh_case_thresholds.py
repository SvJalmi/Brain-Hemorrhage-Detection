
from pathlib import Path
import csv
import numpy as np
import nibabel as nib

ROOT = Path(__file__).resolve().parents[2]

PROB_DIR = ROOT / "results/segmentation/nnunet_fold0_probabilities"
GT_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/labelsTr"
OUTPUT = ROOT / "results/segmentation/nnunet_error_analysis/edh_case_thresholds.csv"

THRESHOLDS = [0.025, 0.05]

def main():
    rows = []

    for path in sorted(PROB_DIR.glob("*.npz")):
        case_id = path.stem
        gt_path = GT_DIR / f"{case_id}.nii.gz"

        gt = np.asarray(nib.load(str(gt_path)).dataobj)
        gt_edh = (gt == 1).transpose(2, 1, 0)

        with np.load(path) as archive:
            edh_probability = archive["probabilities"][1]

        if edh_probability.shape != gt_edh.shape:
            raise ValueError(f"Shape mismatch: {case_id}")

        gt_volume = int(gt_edh.sum())

        for threshold in THRESHOLDS:
            pred = edh_probability >= threshold

            tp = int(np.count_nonzero(pred & gt_edh))
            fp = int(np.count_nonzero(pred & ~gt_edh))
            fn = int(np.count_nonzero(~pred & gt_edh))

            dice_denominator = 2 * tp + fp + fn
            dice = 2 * tp / dice_denominator if dice_denominator else 0.0

            sensitivity = tp / (tp + fn) if tp + fn else 0.0
            precision = tp / (tp + fp) if tp + fp else 0.0

            rows.append({
                "case_id": case_id,
                "threshold": threshold,
                "GT_EDH_voxels": gt_volume,
                "Predicted_EDH_voxels": int(pred.sum()),
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "Dice": dice,
                "Sensitivity": sensitivity,
                "Precision": precision
            })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nCASE-WISE EDH THRESHOLD ANALYSIS")
    print("=" * 105)

    for threshold in THRESHOLDS:
        print(f"\nTHRESHOLD: {threshold}")
        print("-" * 105)
        print(
            f"{'Case':<13}{'GT':>10}{'Pred':>10}"
            f"{'TP':>10}{'FP':>10}{'FN':>10}"
            f"{'Dice':>10}{'Sensitivity':>14}{'Precision':>12}"
        )

        selected = [r for r in rows if r["threshold"] == threshold]

        for r in selected:
            if r["GT_EDH_voxels"] == 0 and r["Predicted_EDH_voxels"] == 0:
                continue

            print(
                f"{r['case_id']:<13}"
                f"{r['GT_EDH_voxels']:>10,}"
                f"{r['Predicted_EDH_voxels']:>10,}"
                f"{r['TP']:>10,}{r['FP']:>10,}{r['FN']:>10,}"
                f"{r['Dice']:>10.4f}"
                f"{r['Sensitivity']:>14.4f}"
                f"{r['Precision']:>12.4f}"
            )

    print("\nSaved:", OUTPUT)

if __name__ == "__main__":
    main()
