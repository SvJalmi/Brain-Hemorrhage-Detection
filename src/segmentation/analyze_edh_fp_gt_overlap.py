
from pathlib import Path
import csv
import numpy as np
import nibabel as nib

ROOT = Path(__file__).resolve().parents[2]

GT_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/labelsTr"
PROB_DIR = ROOT / "results/segmentation/nnunet_fold0_probabilities"
OUTPUT = ROOT / "results/segmentation/nnunet_error_analysis/edh_fp_gt_overlap.csv"

THRESHOLDS = [0.025, 0.05]

LABELS = {
    0: "background",
    1: "epidural",
    2: "intraparenchymal",
    3: "intraventricular",
    4: "subarachnoid",
    5: "subdural",
}

def main():
    totals = {
        t: {label: 0 for label in LABELS}
        for t in THRESHOLDS
    }

    rows = []

    for path in sorted(PROB_DIR.glob("*.npz")):
        case_id = path.stem
        gt = np.asarray(nib.load(str(GT_DIR / f"{case_id}.nii.gz")).dataobj)

        with np.load(path) as archive:
            edh_prob = archive["probabilities"][1].transpose(2, 1, 0)

        if edh_prob.shape != gt.shape:
            raise ValueError(f"Shape mismatch: {case_id}")

        for threshold in THRESHOLDS:
            pred_edh = edh_prob >= threshold
            fp = pred_edh & (gt != 1)

            row = {
                "case_id": case_id,
                "threshold": threshold,
                "total_fp": int(fp.sum())
            }

            for label, name in LABELS.items():
                count = int(np.count_nonzero(fp & (gt == label)))
                totals[threshold][label] += count
                row[f"{name}_fp"] = count

            rows.append(row)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nEDH FALSE-POSITIVE GROUND-TRUTH OVERLAP")
    print("=" * 75)

    for threshold in THRESHOLDS:
        total = sum(totals[threshold].values())

        print(f"\nThreshold: {threshold}")
        print(f"Total FP voxels: {total:,}")

        for label, name in LABELS.items():
            count = totals[threshold][label]
            percentage = 100 * count / total if total else 0

            print(
                f"{name:<20}: {count:>12,} "
                f"({percentage:6.2f}%)"
            )

    print("\nSaved:", OUTPUT)

if __name__ == "__main__":
    main()
