
from pathlib import Path
import csv
import numpy as np
import nibabel as nib

ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/imagesTr"
GT_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/labelsTr"
PROB_DIR = ROOT / "results/segmentation/nnunet_fold0_probabilities"

OUTPUT = ROOT / "results/segmentation/nnunet_error_analysis/edh_fp_intensity.csv"

THRESHOLDS = [0.025, 0.05]

GROUPS = {
    "GT_EDH": 1,
    "FP_background": 0,
    "FP_intrapar": 2,
    "FP_intraventricular": 3,
    "FP_subarachnoid": 4,
    "FP_subdural": 5,
}

def main():
    collected = {
        (threshold, group): []
        for threshold in THRESHOLDS
        for group in GROUPS
    }

    for path in sorted(PROB_DIR.glob("*.npz")):
        case_id = path.stem

        image = np.asarray(
            nib.load(str(IMAGE_DIR / f"{case_id}_0000.nii.gz")).dataobj,
            dtype=np.float32
        )
        gt = np.asarray(
            nib.load(str(GT_DIR / f"{case_id}.nii.gz")).dataobj
        )

        with np.load(path) as archive:
            probability = archive["probabilities"][1].transpose(2, 1, 0)

        if image.shape != gt.shape or probability.shape != gt.shape:
            raise ValueError(f"Shape mismatch: {case_id}")

        collected[(0.025, "GT_EDH")].append(image[gt == 1])
        collected[(0.05, "GT_EDH")].append(image[gt == 1])

        for threshold in THRESHOLDS:
            fp = (probability >= threshold) & (gt != 1)

            for label, group in GROUPS.items():
                if group == 1:
                    continue

                values = image[fp & (gt == group)]
                if values.size:
                    collected[(threshold, label)].append(values)

    rows = []

    print("\nEDH FALSE-POSITIVE CT INTENSITY ANALYSIS")
    print("=" * 100)

    for threshold in THRESHOLDS:
        print(f"\nTHRESHOLD: {threshold}")
        print(
            f"{'Group':<25}{'Voxels':>12}{'Mean':>12}"
            f"{'Median':>12}{'P90':>12}{'P99':>12}"
        )

        for group in GROUPS:
            arrays = collected[(threshold, group)]
            values = np.concatenate(arrays) if arrays else np.array([])

            if values.size:
                mean = float(np.mean(values))
                median, p90, p99 = np.percentile(
                    values, [50, 90, 99]
                )
            else:
                mean = median = p90 = p99 = float("nan")

            print(
                f"{group:<25}{values.size:>12,}"
                f"{mean:>12.2f}{median:>12.2f}"
                f"{p90:>12.2f}{p99:>12.2f}"
            )

            rows.append({
                "threshold": threshold,
                "group": group,
                "voxels": int(values.size),
                "mean_intensity": mean,
                "median_intensity": median,
                "p90_intensity": float(p90),
                "p99_intensity": float(p99),
            })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nSaved:", OUTPUT)

if __name__ == "__main__":
    main()
