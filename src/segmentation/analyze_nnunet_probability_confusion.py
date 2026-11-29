
from pathlib import Path
import csv
import numpy as np
import nibabel as nib

ROOT = Path(__file__).resolve().parents[2]

PROB_DIR = ROOT / "results/segmentation/nnunet_fold0_probabilities"
GT_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/labelsTr"
OUTPUT_DIR = ROOT / "results/segmentation/nnunet_error_analysis"

NAMES = [
    "background",
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
]


def main():
    confusion = np.zeros((6, 6), dtype=np.int64)

    for prob_path in sorted(PROB_DIR.glob("*.npz")):
        case_id = prob_path.stem
        gt_path = GT_DIR / f"{case_id}.nii.gz"

        gt = np.asarray(nib.load(str(gt_path)).dataobj).astype(np.uint8)

        with np.load(prob_path) as archive:
            probabilities = archive["probabilities"]

            # Argmax across the six probability channels.
            predicted = np.argmax(probabilities, axis=0)
            predicted = predicted.transpose(2, 1, 0)

        if predicted.shape != gt.shape:
            raise ValueError(f"Shape mismatch: {case_id}")

        # Rows = ground truth; columns = probability argmax.
        encoded = gt.astype(np.int64) * 6 + predicted.astype(np.int64)
        confusion += np.bincount(
            encoded.ravel(), minlength=36
        ).reshape(6, 6)

        print("Processed:", case_id)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / "probability_argmax_confusion_matrix.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ground_truth"] + NAMES)

        for i, name in enumerate(NAMES):
            writer.writerow([name] + confusion[i].tolist())

    print("\nPROBABILITY ARGMAX CONFUSION MATRIX")
    print("Rows = Ground truth | Columns = Predicted class")
    print("-" * 100)

    print(f"{'GT / Pred':20s}" + "".join(
        f"{name[:16]:>17s}" for name in NAMES
    ))

    for i, name in enumerate(NAMES):
        print(
            f"{name:20s}" +
            "".join(f"{value:17,d}" for value in confusion[i])
        )

    print("\nSaved:", csv_path)


if __name__ == "__main__":
    main()
