
from pathlib import Path
import csv
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT / "results/segmentation/nnunet_fold0_validation/"
    "nnunet_fold0_case_metrics.csv"
)

OUTPUT = (
    ROOT / "results/segmentation/nnunet_error_analysis/"
    "class_detection_coverage.csv"
)


def main():
    with open(INPUT, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    grouped = defaultdict(list)

    for row in rows:
        grouped[row["class_name"]].append(row)

    results = []

    for class_name, items in grouped.items():
        gt_present = sum(int(r["gt_voxels"]) > 0 for r in items)
        pred_present = sum(int(r["pred_voxels"]) > 0 for r in items)

        both_present = sum(
            int(r["gt_voxels"]) > 0 and int(r["pred_voxels"]) > 0
            for r in items
        )

        missed = sum(
            int(r["gt_voxels"]) > 0 and int(r["pred_voxels"]) == 0
            for r in items
        )

        false_only = sum(
            int(r["gt_voxels"]) == 0 and int(r["pred_voxels"]) > 0
            for r in items
        )

        neither = sum(
            int(r["gt_voxels"]) == 0 and int(r["pred_voxels"]) == 0
            for r in items
        )

        results.append({
            "class_name": class_name,
            "total_cases": len(items),
            "gt_present_cases": gt_present,
            "prediction_present_cases": pred_present,
            "both_present_cases": both_present,
            "completely_missed_cases": missed,
            "false_positive_only_cases": false_only,
            "both_absent_cases": neither,
        })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\nCLASS-WISE DETECTION COVERAGE")
    print("-" * 95)

    for r in results:
        print(
            f"{r['class_name']:20s} "
            f"GT={r['gt_present_cases']:2d} "
            f"Pred={r['prediction_present_cases']:2d} "
            f"Both={r['both_present_cases']:2d} "
            f"Missed={r['completely_missed_cases']:2d} "
            f"FP-only={r['false_positive_only_cases']:2d}"
        )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
