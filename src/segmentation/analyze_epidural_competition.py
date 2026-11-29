
from pathlib import Path
import csv
import numpy as np
import nibabel as nib

ROOT = Path(__file__).resolve().parents[2]

PROB_DIR = ROOT / "results/segmentation/nnunet_fold0_probabilities"
GT_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/labelsTr"
OUTPUT = ROOT / "results/segmentation/nnunet_error_analysis/epidural_competition.csv"

CLASSES = [
    "background",
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
]


def main():
    rows = []

    for path in sorted(PROB_DIR.glob("*.npz")):
        case_id = path.stem
        gt = np.asarray(
            nib.load(str(GT_DIR / f"{case_id}.nii.gz")).dataobj
        )

        if not np.any(gt == 1):
            continue

        with np.load(path) as archive:
            probs = archive["probabilities"][:, :, :, :]

            # Probability layout: class, z, y, x.
            # GT layout: x, y, z.
            mask = (gt == 1).transpose(2, 1, 0)

            values = probs[:, mask]

            mean_probs = values.mean(axis=1)
            median_probs = np.median(values, axis=1)
            winning_class = np.argmax(values, axis=0)

            counts = np.bincount(winning_class, minlength=6)

            row = {
                "case_id": case_id,
                "epidural_voxels": int(mask.sum()),
            }

            for i, name in enumerate(CLASSES):
                row[f"{name}_mean_probability"] = float(mean_probs[i])
                row[f"{name}_median_probability"] = float(median_probs[i])
                row[f"{name}_argmax_voxels"] = int(counts[i])

            rows.append(row)

    if not rows:
        raise RuntimeError("No epidural-positive validation cases found.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nEPIDURAL PROBABILITY COMPETITION")
    print("-" * 90)

    for row in rows:
        print(
            f"{row['case_id']:12s} "
            f"voxels={row['epidural_voxels']:7,d} "
            f"EDH={row['epidural_mean_probability']:.4f} "
            f"IPH={row['intraparenchymal_mean_probability']:.4f} "
            f"IVH={row['intraventricular_mean_probability']:.4f} "
            f"SAH={row['subarachnoid_mean_probability']:.4f} "
            f"SDH={row['subdural_mean_probability']:.4f}"
        )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
