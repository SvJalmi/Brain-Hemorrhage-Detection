
from pathlib import Path
import csv
import numpy as np
import nibabel as nib
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/imagesTr"
GT_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/labelsTr"
PROB_DIR = ROOT / "results/segmentation/nnunet_fold0_probabilities"

OUTPUT = ROOT / "results/segmentation/nnunet_error_analysis/edh_bone_boundary_analysis.csv"

THRESHOLDS = [0.025, 0.05]
BONE_MIN = 300
BONE_MAX = 2000

DISTANCE_BINS = [
    ("0_to_3mm", 0, 3),
    ("3_to_10mm", 3, 10),
    ("over_10mm", 10, np.inf),
]

def main():
    rows = []

    for prob_path in sorted(PROB_DIR.glob("*.npz")):
        case_id = prob_path.stem

        image_nii = nib.load(str(IMAGE_DIR / f"{case_id}_0000.nii.gz"))
        gt_nii = nib.load(str(GT_DIR / f"{case_id}.nii.gz"))

        image = np.asarray(image_nii.dataobj, dtype=np.float32)
        gt = np.asarray(gt_nii.dataobj)

        if image.shape != gt.shape:
            raise ValueError(f"Image/GT shape mismatch: {case_id}")

        spacing = image_nii.header.get_zooms()[:3]

        # Provisional high-attenuation mask, in the original CT grid.
        bone_mask = (image >= BONE_MIN) & (image <= BONE_MAX)

        if not np.any(bone_mask):
            print(f"Skipping {case_id}: no voxels in bone intensity range")
            continue

        # Distance in millimetres to the nearest bone-mask voxel.
        distance_mm = distance_transform_edt(
            ~bone_mask,
            sampling=spacing
        )

        gt_edh = gt == 1

        with np.load(prob_path) as archive:
            edh_probability = archive["probabilities"][1].transpose(2, 1, 0)

        if edh_probability.shape != gt.shape:
            raise ValueError(f"Probability/GT shape mismatch: {case_id}")

        for threshold in THRESHOLDS:
            predicted_edh = edh_probability >= threshold
            false_positive = predicted_edh & ~gt_edh

            fp_total = int(false_positive.sum())
            bone_voxels = int(bone_mask.sum())

            row = {
                "case_id": case_id,
                "threshold": threshold,
                "bone_mask_voxels": bone_voxels,
                "total_fp": fp_total,
            }

            for name, lower, upper in DISTANCE_BINS:
                if np.isinf(upper):
                    region = false_positive & (distance_mm >= lower)
                else:
                    region = (
                        false_positive
                        & (distance_mm >= lower)
                        & (distance_mm < upper)
                    )

                count = int(region.sum())
                percentage = (
                    100.0 * count / fp_total if fp_total else 0.0
                )

                row[f"{name}_fp"] = count
                row[f"{name}_percentage"] = percentage

            rows.append(row)

    if not rows:
        raise RuntimeError("No validation cases were analysed.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nEDH FALSE-POSITIVE DISTANCE ANALYSIS")
    print("=" * 100)

    for threshold in THRESHOLDS:
        selected = [r for r in rows if r["threshold"] == threshold]

        total_fp = sum(r["total_fp"] for r in selected)

        print(f"\nTHRESHOLD: {threshold}")
        print("Total false-positive voxels:", f"{total_fp:,}")

        for name, _, _ in DISTANCE_BINS:
            count = sum(r[f"{name}_fp"] for r in selected)
            percentage = 100 * count / total_fp if total_fp else 0

            print(
                f"{name:<12}: {count:>12,} voxels "
                f"({percentage:.2f}%)"
            )

    print("\nSaved:", OUTPUT)

if __name__ == "__main__":
    main()
