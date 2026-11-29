
from pathlib import Path
import json
import csv
import numpy as np
import nibabel as nib

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25"
SPLIT_FILE = (
    ROOT / "nnunet/nnUNet_preprocessed/"
    "Dataset501_MBHSeg25/splits_final.json"
)
OUTPUT = (
    ROOT / "results/segmentation/nnunet_error_analysis/"
    "train_validation_class_distribution.csv"
)

CLASSES = {
    1: "epidural",
    2: "intraparenchymal",
    3: "intraventricular",
    4: "subarachnoid",
    5: "subdural",
}


def main():
    with open(SPLIT_FILE, encoding="utf-8") as f:
        split = json.load(f)[0]

    partitions = {
        "train": split["train"],
        "validation": split["val"],
    }

    results = []

    for partition, case_ids in partitions.items():
        print(f"\nAnalyzing {partition}: {len(case_ids)} cases")

        volumes = {label: [] for label in CLASSES}

        for case_id in case_ids:
            path = DATASET / "labelsTr" / f"{case_id}.nii.gz"
            if not path.exists():
                raise FileNotFoundError(path)

            data = np.asarray(nib.load(str(path)).dataobj)

            for label in CLASSES:
                count = int(np.count_nonzero(data == label))
                if count > 0:
                    volumes[label].append(count)

        for label, name in CLASSES.items():
            values = volumes[label]
            results.append({
                "partition": partition,
                "class_name": name,
                "total_cases": len(case_ids),
                "positive_cases": len(values),
                "absent_cases": len(case_ids) - len(values),
                "total_voxels": sum(values),
                "mean_voxels_per_positive_case": (
                    round(float(np.mean(values)), 2) if values else 0
                ),
                "median_voxels_per_positive_case": (
                    round(float(np.median(values)), 2) if values else 0
                ),
                "minimum_lesion_voxels": min(values) if values else 0,
                "maximum_lesion_voxels": max(values) if values else 0,
            })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\nTRAINING VS VALIDATION CLASS DISTRIBUTION")
    print("-" * 100)

    for r in results:
        print(
            f"{r['partition']:10s} "
            f"{r['class_name']:20s} "
            f"Positive={r['positive_cases']:3d}/{r['total_cases']:3d} "
            f"Median voxels={r['median_voxels_per_positive_case']:10,.0f} "
            f"Min={r['minimum_lesion_voxels']:8,d} "
            f"Max={r['maximum_lesion_voxels']:8,d}"
        )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
