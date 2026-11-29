import json
import pickle
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SPLIT_FILE = (
    ROOT / "nnunet/nnUNet_preprocessed/"
    "Dataset501_MBHSeg25/splits_final.json"
)

METADATA_DIR = (
    ROOT / "nnunet/nnUNet_preprocessed/"
    "Dataset501_MBHSeg25/nnUNetPlans_2d"
)

with open(SPLIT_FILE, "r") as f:
    train_ids = json.load(f)[0]["train"]

edh_positive = []

for case_id in train_ids:
    with open(METADATA_DIR / f"{case_id}.pkl", "rb") as f:
        metadata = pickle.load(f)

    locations = metadata["class_locations"].get(1, [])

    if len(locations) > 0:
        edh_positive.append(case_id)

n = len(train_ids)
n_edh = len(edh_positive)

probabilities = np.array([
    0.7 / n + (0.3 / n_edh if case in edh_positive else 0)
    for case in train_ids
])

print("Total training cases:", n)
print("EDH-positive cases:", n_edh)
print("EDH-negative cases:", n - n_edh)
print("Probability sum:", probabilities.sum())
print("EDH-positive selection probability:",
      probabilities[[c in edh_positive for c in train_ids]].sum())

print("\nEDH-positive case probabilities:")

for case, probability in zip(train_ids, probabilities):
    if case in edh_positive:
        print(case, f"{probability:.6f}")

assert len(train_ids) == 107
assert n_edh == 12
assert np.isclose(probabilities.sum(), 1.0)
assert np.all(probabilities > 0)

print("\nSampling probability verification PASSED.")