import json
import nibabel as nib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25"
SPLIT_FILE = ROOT / "nnunet/nnUNet_preprocessed/Dataset501_MBHSeg25/splits_final.json"

with open(SPLIT_FILE, "r") as f:
    splits = json.load(f)

train_ids = splits[0]["train"]

total_voxels = 0
positive_cases = 0
positive_slices = 0
case_volumes = []

for case_id in train_ids:
    label_path = DATA_DIR / "labelsTr" / f"{case_id}.nii.gz"
    label = nib.load(str(label_path)).get_fdata()

    edh_mask = label == 1
    voxel_count = int(edh_mask.sum())

    total_voxels += voxel_count

    if voxel_count > 0:
        positive_cases += 1
        positive_slices += int(edh_mask.any(axis=(0, 1)).sum())
        case_volumes.append((case_id, voxel_count))

print("\nEDH TRAINING DATA ANALYSIS")
print("-" * 40)
print("Training cases:", len(train_ids))
print("EDH-positive cases:", positive_cases)
print("EDH-negative cases:", len(train_ids) - positive_cases)
print("Total EDH voxels:", total_voxels)
print("EDH-positive axial slices:", positive_slices)
print("\nPer-case EDH voxel counts:")

for case_id, count in case_volumes:
    print(f"{case_id}: {count:,}")