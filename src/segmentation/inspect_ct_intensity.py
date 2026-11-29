
from pathlib import Path
import numpy as np
import nibabel as nib

ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/imagesTr"

CASES = ["case_0043", "case_0068", "case_0034", "case_0055"]

print("\nCT INTENSITY AND SPACING INSPECTION")
print("=" * 75)

for case_id in CASES:
    path = IMAGE_DIR / f"{case_id}_0000.nii.gz"
    nii = nib.load(str(path))
    data = np.asarray(nii.dataobj, dtype=np.float32)

    print(f"\n{case_id}")
    print("Shape:", data.shape)
    print("Spacing (mm):", nii.header.get_zooms()[:3])
    print("Minimum:", float(np.min(data)))
    print("Maximum:", float(np.max(data)))
    print("Percentiles:", np.percentile(data, [1, 25, 50, 75, 95, 99]))

print("\nInspection completed.")
