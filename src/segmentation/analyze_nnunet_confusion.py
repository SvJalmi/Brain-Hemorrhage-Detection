
from pathlib import Path
import csv

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

GT_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/labelsTr"
PRED_DIR = ROOT / "results/segmentation/nnunet_fold0_validation"
OUTPUT_DIR = ROOT / "results/segmentation/nnunet_fold0_validation"

CLASSES = {
    0: "background",
    1: "epidural",
    2: "intraparenchymal",
    3: "intraventricular",
    4: "subarachnoid",
    5: "subdural",
}

def main():
    matrix = np.zeros((6, 6), dtype=np.int64)
    case_rows = []

    case_files = sorted(GT_DIR.glob("case_*.nii.gz"))

    if not case_files:
        raise FileNotFoundError("No ground-truth cases found")

    for gt_path in case_files:
        case_id = gt_path.name.replace(".nii.gz", "")
        pred_path = PRED_DIR / f"{case_id}.nii.gz"

        if not pred_path.exists():
            continue

        gt_img = nib.load(str(gt_path))
        pred_img = nib.load(str(pred_path))

        gt = np.asarray(gt_img.dataobj).astype(np.int16)
        pred = np.asarray(pred_img.dataobj).astype(np.int16)

        if gt.shape != pred.shape:
            raise ValueError(f"Shape mismatch: {case_id}")

        if not np.all(np.isin(gt, list(CLASSES))):
            raise ValueError(f"Unexpected GT labels: {case_id}")

        if not np.all(np.isin(pred, list(CLASSES))):
            raise ValueError(f"Unexpected prediction labels: {case_id}")

        # Rows = ground truth; columns = prediction
        counts = np.bincount(
            gt.ravel() * 6 + pred.ravel(),
            minlength=36
        ).reshape(6, 6)

        matrix += counts

        row = {"case_id": case_id}

        for label, name in CLASSES.items():
            row[f"GT_{name}"] = int((gt == label).sum())
            row[f"Pred_{name}"] = int((pred == label).sum())

        case_rows.append(row)
        print("Processed:", case_id)

    if not case_rows:
        raise RuntimeError("No matching prediction and GT cases found")

    matrix_df = pd.DataFrame(
        matrix,
        index=[CLASSES[i] for i in range(6)],
        columns=[CLASSES[i] for i in range(6)]
    )

    matrix_df.index.name = "Ground_Truth"

    matrix_path = OUTPUT_DIR / "nnunet_voxel_confusion_matrix.csv"
    matrix_df.to_csv(matrix_path)

    distribution_df = pd.DataFrame(case_rows)
    distribution_path = OUTPUT_DIR / "nnunet_case_label_distribution.csv"
    distribution_df.to_csv(distribution_path, index=False)

    print("\nVOXEL-LEVEL CONFUSION MATRIX")
    print("Rows = Ground Truth | Columns = Prediction")
    print(matrix_df.to_string())

    print("\nTOTAL LABEL VOXELS")
    for label, name in CLASSES.items():
        gt_total = int(matrix[label, :].sum())
        pred_total = int(matrix[:, label].sum())
        print(
            f"{name:20s} "
            f"GT={gt_total:12,d} "
            f"Pred={pred_total:12,d}"
        )

    print("\nCases analyzed:", len(case_rows))
    print("Confusion matrix:", matrix_path)
    print("Label distribution:", distribution_path)

if __name__ == "__main__":
    main()
