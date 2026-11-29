
from pathlib import Path
import csv
import math
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]

INPUT_CSV = (
    ROOT / "results/segmentation/nnunet_fold0_validation/"
    "nnunet_fold0_case_metrics.csv"
)

OUTPUT_DIR = ROOT / "results/segmentation/nnunet_error_analysis"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def number(row, key):
    value = row.get(key, "")
    try:
        result = float(value)
        return result if math.isfinite(result) else 0.0
    except (ValueError, TypeError):
        return 0.0


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(INPUT_CSV)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_csv(INPUT_CSV)

    if not rows:
        raise ValueError("The case metrics CSV is empty.")

    print("Loaded validation records:", len(rows))

    # 1. Aggregate errors by hemorrhage subtype.
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["class_name"]].append(row)

    class_results = []

    for class_name, items in grouped.items():
        tp = sum(number(r, "tp_voxels") for r in items)
        fp = sum(number(r, "fp_voxels") for r in items)
        fn = sum(number(r, "fn_voxels") for r in items)
        gt = sum(number(r, "gt_voxels") for r in items)
        pred = sum(number(r, "pred_voxels") for r in items)

        class_results.append({
            "class_name": class_name,
            "cases": len(items),
            "total_tp": int(tp),
            "total_fp": int(fp),
            "total_fn": int(fn),
            "total_gt_voxels": int(gt),
            "total_pred_voxels": int(pred),
            "pooled_dice": (
                2 * tp / (2 * tp + fp + fn)
                if (2 * tp + fp + fn) else 0
            ),
            "pooled_sensitivity": tp / gt if gt else 0,
            "pooled_precision": tp / pred if pred else 0,
            "prediction_gt_volume_ratio": pred / gt if gt else "",
        })

    class_results.sort(
        key=lambda r: r["total_fp"], reverse=True
    )

    write_csv(
        OUTPUT_DIR / "class_error_analysis.csv",
        class_results
    )

    # 2. Add volume ratios and rank case/class combinations.
    case_results = []

    for row in rows:
        gt = number(row, "gt_voxels")
        pred = number(row, "pred_voxels")

        result = {
            "case_id": row["case_id"],
            "class_name": row["class_name"],
            "dice": row["dice"],
            "sensitivity": row["sensitivity"],
            "precision": row["precision"],
            "tp_voxels": int(number(row, "tp_voxels")),
            "fp_voxels": int(number(row, "fp_voxels")),
            "fn_voxels": int(number(row, "fn_voxels")),
            "gt_voxels": int(gt),
            "pred_voxels": int(pred),
            "prediction_gt_volume_ratio": (
                round(pred / gt, 4) if gt else ""
            ),
            "volume_difference_voxels": int(pred - gt),
        }
        case_results.append(result)

    # Highest FP and FN combinations.
    fp_ranked = sorted(
        case_results,
        key=lambda r: r["fp_voxels"],
        reverse=True
    )[:15]

    fn_ranked = sorted(
        case_results,
        key=lambda r: r["fn_voxels"],
        reverse=True
    )[:15]

    dice_ranked = sorted(
        case_results,
        key=lambda r: (
            float(r["dice"])
            if r["dice"] not in ("", "nan", "NaN") else 1
        )
    )[:15]

    write_csv(OUTPUT_DIR / "top_false_positive_cases.csv", fp_ranked)
    write_csv(OUTPUT_DIR / "top_false_negative_cases.csv", fn_ranked)
    write_csv(OUTPUT_DIR / "lowest_dice_cases.csv", dice_ranked)
    write_csv(OUTPUT_DIR / "all_case_error_analysis.csv", case_results)

    # 3. Print class-wise summary.
    print("\nCLASS-WISE POOLED ERROR ANALYSIS")
    print("-" * 100)

    for r in class_results:
        ratio = r["prediction_gt_volume_ratio"]
        ratio_text = f"{ratio:.3f}" if ratio != "" else "N/A"

        print(
            f"{r['class_name']:20s} "
            f"FP={r['total_fp']:9,d} "
            f"FN={r['total_fn']:9,d} "
            f"Dice={r['pooled_dice']:.4f} "
            f"Volume ratio={ratio_text}"
        )

    # 4. Print highest error cases.
    for title, ranked, metric in [
        ("TOP 10 FALSE-POSITIVE CASES", fp_ranked, "fp_voxels"),
        ("TOP 10 FALSE-NEGATIVE CASES", fn_ranked, "fn_voxels"),
    ]:
        print(f"\n{title}")
        print("-" * 75)

        for r in ranked[:10]:
            print(
                f"{r['case_id']:12s} "
                f"{r['class_name']:20s} "
                f"{metric.upper()}={r[metric]:9,d} "
                f"Dice={r['dice']}"
            )

    print("\nAnalysis files saved in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
