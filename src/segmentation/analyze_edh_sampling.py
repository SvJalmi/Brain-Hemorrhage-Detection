import json
import pickle
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

split_file = ROOT / "nnunet/nnUNet_preprocessed/Dataset501_MBHSeg25/splits_final.json"
metadata_dir = ROOT / "nnunet/nnUNet_preprocessed/Dataset501_MBHSeg25/nnUNetPlans_2d"

with open(split_file) as f:
    train_ids = json.load(f)[0]["train"]

total_coordinates = 0
total_slices = 0
positive_cases = []

for case_id in train_ids:
    metadata_path = metadata_dir / f"{case_id}.pkl"

    with open(metadata_path, "rb") as f:
        metadata = pickle.load(f)

    locations = metadata["class_locations"].get(1, [])
    locations = np.asarray(locations)

    if locations.size == 0:
        continue

    unique_slices = np.unique(locations[:, 1])

    total_coordinates += len(locations)
    total_slices += len(unique_slices)

    positive_cases.append(
        (case_id, len(locations), len(unique_slices))
    )

print("\nEDH SAMPLING ANALYSIS")
print("-" * 55)
print("Training cases:", len(train_ids))
print("EDH-positive cases:", len(positive_cases))
print("Stored EDH coordinates:", total_coordinates)
print("Distinct EDH-positive slices:", total_slices)
print("\nCase-wise results:")
for case_id, coordinates, slices in positive_cases:
    print(f"{case_id}: {coordinates:,} coordinates, {slices} slices")