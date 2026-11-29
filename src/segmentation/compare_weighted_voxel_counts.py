from pathlib import Path
import nibabel as nib
import numpy as np
folders = {"BASELINE": "results/segmentation/nnunet_fold0_validation", "EDH-WEIGHTED": "results/segmentation/edh_weighted_epoch0_validation"}
labels = ["Background", "Epidural", "Intraparenchymal", "Intraventricular", "Subarachnoid", "Subdural"]
for name, folder in folders.items():
    print("\n" + name)
    total = np.zeros(6, dtype=np.int64)
    files = list(Path(folder).glob("*.nii.gz"))
    for f in files:
        a = np.asarray(nib.load(str(f)).dataobj, dtype=np.int16)
        total += np.bincount(a.ravel(), minlength=6)[:6]
    print("Cases:", len(files))
    for i, label in enumerate(labels):
        print(f"{label:20s}: {total[i]:,}")
