
from pathlib import Path
import csv
import numpy as np
import nibabel as nib

ROOT = Path(__file__).resolve().parents[2]

GT_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/labelsTr"
PROB_DIR = ROOT / "results/segmentation/nnunet_fold0_probabilities"
OUTPUT = ROOT / "results/segmentation/nnunet_error_analysis/edh_probability_separability.csv"

LABELS = {
    0: "background",
    1: "epidural",
    2: "intraparenchymal",
    3: "intraventricular",
    4: "subarachnoid",
    5: "subdural",
}

THRESHOLDS = [0.025, 0.05]

def main():
    values_by_class = {label: [] for label in LABELS}

    for path in sorted(PROB_DIR.glob("*.npz")):
        case_id = path.stem

        gt = np.asarray(
            nib.load(str(GT_DIR / f"{case_id}.nii.gz")).dataobj
        )

        with np.load(path) as archive:
            edh_prob = archive["probabilities"][1].transpose(2, 1, 0)

        if edh_prob.shape != gt.shape:
            raise ValueError(f"Shape mismatch: {case_id}")

        for label in LABELS:
            mask = gt == label
            if np.any(mask):
                values_by_class[label].append(edh_prob[mask])

    rows = []

    print("\nEDH PROBABILITY SEPARABILITY")
    print("=" * 105)
    print(
        f"{'GT class':<22}{'Voxels':>12}{'Mean':>10}"
        f"{'Median':>10}{'P90':>10}{'P99':>10}"
        f"{'>0.025':>12}{'>0.05':>12}"
    )

    for label, name in LABELS.items():
        arrays = values_by_class[label]
        values = np.concatenate(arrays) if arrays else np.array([])

        if not values.size:
            continue

        p90, p99 = np.percentile(values, [90, 99])

        row = {
            "ground_truth_class": name,
            "voxels": int(values.size),
            "mean_probability": float(values.mean()),
            "median_probability": float(np.median(values)),
            "p90_probability": float(p90),
            "p99_probability": float(p99),
            "above_0.025_percent": float(100 * np.mean(values >= 0.025)),
            "above_0.05_percent": float(100 * np.mean(values >= 0.05)),
        }
        rows.append(row)

        print(
            f"{name:<22}{values.size:>12,}"
            f"{row['mean_probability']:>10.4f}"
            f"{row['median_probability']:>10.4f}"
            f"{p90:>10.4f}{p99:>10.4f}"
            f"{row['above_0.025_percent']:>11.2f}%"
            f"{row['above_0.05_percent']:>11.2f}%"
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nSaved:", OUTPUT)

if __name__ == "__main__":
    main()
