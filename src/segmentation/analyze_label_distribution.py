
import json
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

LABEL_DIR = (
    ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/labelsTr"
)

SPLIT_FILE = (
    ROOT / "nnunet/nnUNet_preprocessed/"
    "Dataset501_MBHSeg25/splits_final.json"
)

NAMES = {
    1: "Epidural",
    2: "Intraparenchymal",
    3: "Intraventricular",
    4: "Subarachnoid",
    5: "Subdural",
}

def main():
    with open(SPLIT_FILE, encoding="utf-8") as f:
        splits = json.load(f)

    fold = splits[0]
    totals = {}

    print("\nFOLD 0 LABEL DISTRIBUTION")
    print("-" * 90)

    for partition in ["train", "val"]:
        case_ids = fold[partition]
        counts = np.zeros(6, dtype=np.int64)

        for case_id in case_ids:
            path = LABEL_DIR / f"{case_id}.nii.gz"

            if not path.exists():
                raise FileNotFoundError(path)

            data = np.asarray(nib.load(str(path)).dataobj)
            counts += np.bincount(
                data.astype(np.int64).ravel(),
                minlength=6
            )[:6]

        totals[partition] = counts

        print(f"\n{partition.upper()} ({len(case_ids)} cases)")
        for label, name in NAMES.items():
            print(f"{name:20s}: {counts[label]:,}")

        print(f"{'Background':20s}: {counts[0]:,}")

    print("\nVALIDATION / TRAINING VOXEL RATIOS")
    print("-" * 45)

    for label, name in NAMES.items():
        train_count = totals["train"][label]
        val_count = totals["val"][label]

        ratio = val_count / train_count if train_count else float("nan")

        print(f"{name:20s}: {ratio:.4f}")

    print("\nAnalysis completed.")

if __name__ == "__main__":
    main()
