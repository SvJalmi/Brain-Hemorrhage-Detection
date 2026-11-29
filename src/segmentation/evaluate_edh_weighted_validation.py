
from pathlib import Path
import csv
import json

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


ROOT = Path(__file__).resolve().parents[2]

PRED_DIR = ROOT / "nnunet/nnUNet_results/Dataset501_MBHSeg25/EDHWeightedFullInitTrainer__nnUNetPlans__2d/fold_0/validation"
GT_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/labelsTr"
SPLIT_FILE = ROOT / "nnunet/nnUNet_preprocessed/Dataset501_MBHSeg25/splits_final.json"

OUTPUT_DIR = ROOT / "results/segmentation/edh_weighted_fullinit_evaluation"

CLASSES = {
    1: "epidural",
    2: "intraparenchymal",
    3: "intraventricular",
    4: "subarachnoid",
    5: "subdural",
}


def calculate_hd95(pred, gt, spacing):
    if not pred.any() or not gt.any():
        return float("nan")

    structure = np.ones((3, 3, 3), dtype=bool)

    pred_surface = pred ^ binary_erosion(
        pred, structure=structure, border_value=0
    )
    gt_surface = gt ^ binary_erosion(
        gt, structure=structure, border_value=0
    )

    distance_to_gt = distance_transform_edt(
        ~gt_surface, sampling=spacing
    )
    distance_to_pred = distance_transform_edt(
        ~pred_surface, sampling=spacing
    )

    distances = np.concatenate([
        distance_to_gt[pred_surface],
        distance_to_pred[gt_surface],
    ])

    return float(np.percentile(distances, 95))


def calculate_metrics(pred, gt, spacing):
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())

    pred_count = int(pred.sum())
    gt_count = int(gt.sum())

    if pred_count == 0 and gt_count == 0:
        dice = iou = float("nan")
        sensitivity = precision = float("nan")
        hd95 = float("nan")
    else:
        dice = 2 * tp / (2 * tp + fp + fn)
        iou = tp / (tp + fp + fn)

        sensitivity = tp / gt_count if gt_count else float("nan")
        precision = tp / pred_count if pred_count else float("nan")

        hd95 = calculate_hd95(pred, gt, spacing)

    return {
        "dice": dice,
        "iou": iou,
        "sensitivity": sensitivity,
        "precision": precision,
        "hd95_mm": hd95,
        "tp_voxels": tp,
        "fp_voxels": fp,
        "fn_voxels": fn,
        "gt_voxels": gt_count,
        "pred_voxels": pred_count,
    }


def main():
    with open(SPLIT_FILE, encoding="utf-8") as f:
        case_ids = json.load(f)[0]["val"]

    case_rows = []
    print("Starting nnU-Net fold 0 validation evaluation")
    print("Validation cases:", len(case_ids))

    for case_id in case_ids:
        pred_path = PRED_DIR / f"{case_id}.nii.gz"
        gt_path = GT_DIR / f"{case_id}.nii.gz"

        if not pred_path.exists() or not gt_path.exists():
            raise FileNotFoundError(
                f"Missing prediction or ground truth: {case_id}"
            )

        pred_img = nib.load(str(pred_path))
        gt_img = nib.load(str(gt_path))

        if pred_img.shape != gt_img.shape:
            raise ValueError(f"Shape mismatch: {case_id}")

        affine_diff = np.max(
            np.abs(pred_img.affine - gt_img.affine)
        )

        if affine_diff > 1e-3:
            raise ValueError(
                f"Affine mismatch: {case_id}, difference={affine_diff}"
            )

        pred_data = np.asarray(pred_img.dataobj)
        gt_data = np.asarray(gt_img.dataobj)

        spacing = tuple(float(x) for x in gt_img.header.get_zooms()[:3])

        for label, class_name in CLASSES.items():
            pred_mask = pred_data == label
            gt_mask = gt_data == label

            metrics = calculate_metrics(
                pred_mask, gt_mask, spacing
            )

            case_rows.append({
                "case_id": case_id,
                "class_id": label,
                "class_name": class_name,
                "affine_max_difference": affine_diff,
                **metrics,
            })

        print("Evaluated:", case_id)

    case_fields = list(case_rows[0].keys())

    case_csv = OUTPUT_DIR / "nnunet_fold0_case_metrics.csv"

    with open(case_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=case_fields)
        writer.writeheader()
        writer.writerows(case_rows)

    summary_rows = []

    for label, class_name in CLASSES.items():
        rows = [
            r for r in case_rows if r["class_id"] == label
        ]

        summary = {
            "class_id": label,
            "class_name": class_name,
            "cases": len(rows),
        }

        for metric in [
            "dice", "iou", "sensitivity", "precision", "hd95_mm"
        ]:
            values = [
                r[metric] for r in rows
                if np.isfinite(r[metric])
            ]
            summary[metric + "_mean"] = (
                float(np.mean(values)) if values else float("nan")
            )

        for count in ["tp_voxels", "fp_voxels", "fn_voxels"]:
            summary[count] = sum(r[count] for r in rows)

        summary_rows.append(summary)

    summary_csv = OUTPUT_DIR / "nnunet_fold0_class_summary.csv"

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(summary_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nCLASS-WISE VALIDATION RESULTS")
    print("-" * 75)

    for row in summary_rows:
        print(
            f"{row['class_name']:20s} "
            f"Dice={row['dice_mean']:.4f} "
            f"IoU={row['iou_mean']:.4f} "
            f"Sensitivity={row['sensitivity_mean']:.4f} "
            f"Precision={row['precision_mean']:.4f} "
            f"HD95={row['hd95_mm_mean']:.3f} mm"
        )

    print("\nEvaluation completed.")
    print("Case metrics:", case_csv)
    print("Class summary:", summary_csv)


if __name__ == "__main__":
    main()
