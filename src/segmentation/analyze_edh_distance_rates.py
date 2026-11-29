
from pathlib import Path
import csv
import numpy as np
import nibabel as nib
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/imagesTr"
GT_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/labelsTr"
PROB_DIR = ROOT / "results/segmentation/nnunet_fold0_probabilities"

OUTPUT = ROOT / "results/segmentation/nnunet_error_analysis/edh_distance_rates.csv"

THRESHOLDS = [0.025, 0.05]
BONE_MIN, BONE_MAX = 300, 2000

BINS = [
    ("0_to_3mm", 0, 3),
    ("3_to_10mm", 3, 10),
    ("over_10mm", 10, np.inf),
]

def main():
    totals = {
        (t, name): {"eligible": 0, "fp": 0, "predicted": 0}
        for t in THRESHOLDS
        for name, _, _ in BINS
    }

    for path in sorted(PROB_DIR.glob("*.npz")):
        case_id = path.stem

        image_nii = nib.load(str(IMAGE_DIR / f"{case_id}_0000.nii.gz"))
        gt_nii = nib.load(str(GT_DIR / f"{case_id}.nii.gz"))

        image = np.asarray(image_nii.dataobj, dtype=np.float32)
        gt = np.asarray(gt_nii.dataobj)

        spacing = image_nii.header.get_zooms()[:3]

        bone = (image >= BONE_MIN) & (image <= BONE_MAX)
        if not np.any(bone):
            continue

        distance = distance_transform_edt(~bone, sampling=spacing)

        gt_edh = gt == 1

        with np.load(path) as archive:
            edh_prob = archive["probabilities"][1].transpose(2, 1, 0)

        if edh_prob.shape != gt.shape:
            raise ValueError(f"Shape mismatch: {case_id}")

        # All non-EDH voxels are eligible for false-positive counting.
        eligible_mask = ~gt_edh

        for threshold in THRESHOLDS:
            pred = edh_prob >= threshold
            fp_mask = pred & eligible_mask

            for name, lower, upper in BINS:
                if np.isinf(upper):
                    region = (
                        eligible_mask
                        & (distance >= lower)
                    )
                else:
                    region = (
                        eligible_mask
                        & (distance >= lower)
                        & (distance < upper)
                    )

                key = (threshold, name)
                totals[key]["eligible"] += int(region.sum())
                totals[key]["fp"] += int((fp_mask & region).sum())
                totals[key]["predicted"] += int((pred & region).sum())

    print("\nEDH FALSE-POSITIVE RATE BY DISTANCE")
    print("=" * 95)

    rows = []

    for threshold in THRESHOLDS:
        print(f"\nThreshold: {threshold}")
        print(
            f"{'Distance':<15}{'Eligible voxels':>20}"
            f"{'FP voxels':>15}{'FP rate (%)':>15}"
        )

        for name, _, _ in BINS:
            values = totals[(threshold, name)]
            eligible = values["eligible"]
            fp = values["fp"]
            rate = 100 * fp / eligible if eligible else 0

            print(
                f"{name:<15}{eligible:>20,}"
                f"{fp:>15,}{rate:>14.5f}%"
            )

            rows.append({
                "threshold": threshold,
                "distance_band": name,
                "eligible_voxels": eligible,
                "false_positive_voxels": fp,
                "false_positive_rate_percent": rate,
            })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nSaved:", OUTPUT)

if __name__ == "__main__":
    main()
