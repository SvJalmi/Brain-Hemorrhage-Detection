
from pathlib import Path
import json
import csv
import numpy as np
import nibabel as nib

ROOT = Path(__file__).resolve().parents[2]

SPLIT_FILE = ROOT / "nnunet/nnUNet_preprocessed/Dataset501_MBHSeg25/splits_final.json"
GT_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/labelsTr"
OUTPUT = ROOT / "results/segmentation/nnunet_error_analysis/edh_sdh_fold0_train.csv"

def main():
    with open(SPLIT_FILE, "r", encoding="utf-8") as f:
        splits = json.load(f)

    train_cases = splits[0]["train"]

    rows = []

    for case_id in train_cases:
        path = GT_DIR / f"{case_id}.nii.gz"
        nii = nib.load(str(path))
        mask = np.asarray(nii.dataobj)

        edh = int(np.count_nonzero(mask == 1))
        sdh = int(np.count_nonzero(mask == 5))

        if edh and sdh:
            category = "EDH_and_SDH"
        elif edh:
            category = "EDH_only"
        elif sdh:
            category = "SDH_only"
        else:
            category = "Neither"

        voxel_volume = float(np.prod(nii.header.get_zooms()[:3]))

        rows.append({
            "case_id": case_id,
            "category": category,
            "EDH_voxels": edh,
            "SDH_voxels": sdh,
            "EDH_volume_ml": edh * voxel_volume / 1000,
            "SDH_volume_ml": sdh * voxel_volume / 1000
        })

    print("\nFOLD-0 TRAINING-ONLY EDH/SDH AUDIT")
    print("=" * 65)
    print("Training cases:", len(rows))

    for category in ["EDH_and_SDH", "EDH_only", "SDH_only", "Neither"]:
        selected = [r for r in rows if r["category"] == category]
        print(f"{category:<20}: {len(selected):>4} cases")

    for name, key in [
        ("EDH", "EDH_volume_ml"),
        ("SDH", "SDH_volume_ml")
    ]:
        volumes = np.array([r[key] for r in rows if r[key] > 0])
        print(
            f"{name} positive cases={len(volumes)}, "
            f"median volume={np.median(volumes):.3f} ml"
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nSaved:", OUTPUT)

if __name__ == "__main__":
    main()
