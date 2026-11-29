
from pathlib import Path
import csv
import numpy as np
import nibabel as nib

ROOT = Path(__file__).resolve().parents[2]

GT_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/labelsTr"
OUTPUT = ROOT / "results/segmentation/nnunet_error_analysis/edh_sdh_cooccurrence.csv"

def main():
    rows = []

    for path in sorted(GT_DIR.glob("*.nii.gz")):
        case_id = path.name.replace(".nii.gz", "")

        nii = nib.load(str(path))
        mask = np.asarray(nii.dataobj)

        edh_voxels = int(np.count_nonzero(mask == 1))
        sdh_voxels = int(np.count_nonzero(mask == 5))

        edh_present = edh_voxels > 0
        sdh_present = sdh_voxels > 0

        if edh_present and sdh_present:
            category = "EDH_and_SDH"
        elif edh_present:
            category = "EDH_only"
        elif sdh_present:
            category = "SDH_only"
        else:
            category = "Neither"

        voxel_volume_mm3 = float(np.prod(nii.header.get_zooms()[:3]))

        rows.append({
            "case_id": case_id,
            "category": category,
            "EDH_voxels": edh_voxels,
            "SDH_voxels": sdh_voxels,
            "EDH_volume_ml": edh_voxels * voxel_volume_mm3 / 1000,
            "SDH_volume_ml": sdh_voxels * voxel_volume_mm3 / 1000,
            "EDH_SDH_voxel_ratio": (
                edh_voxels / sdh_voxels if sdh_voxels else 0
            )
        })

    if not rows:
        raise RuntimeError("No training masks found.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    categories = ["EDH_and_SDH", "EDH_only", "SDH_only", "Neither"]

    print("\nTRAINING EDH-SDH CO-OCCURRENCE ANALYSIS")
    print("=" * 65)

    for category in categories:
        selected = [r for r in rows if r["category"] == category]
        print(f"{category:<20}: {len(selected):>4} cases")

    print("\nEDH AND SDH VOLUME SUMMARY")
    print("-" * 65)

    for class_name, key in [
        ("EDH", "EDH_volume_ml"),
        ("SDH", "SDH_volume_ml")
    ]:
        volumes = np.array([
            r[key] for r in rows if r[key] > 0
        ])

        if volumes.size:
            print(
                f"{class_name}: cases={len(volumes)}, "
                f"median={np.median(volumes):.3f} ml, "
                f"min={volumes.min():.3f} ml, "
                f"max={volumes.max():.3f} ml"
            )

    print("\nCASES CONTAINING BOTH EDH AND SDH")
    print("-" * 65)

    for r in rows:
        if r["category"] == "EDH_and_SDH":
            print(
                f"{r['case_id']}: "
                f"EDH={r['EDH_voxels']:,} voxels, "
                f"SDH={r['SDH_voxels']:,} voxels"
            )

    print("\nSaved:", OUTPUT)

if __name__ == "__main__":
    main()
