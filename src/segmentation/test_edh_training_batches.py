
import sys
import torch
import importlib
from pathlib import Path

# ==================================================
# 1. PROJECT PATHS AND IMPORTS
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "custom_trainers"))

from nnunetv2.run.run_training import get_trainer_from_args

trainer_module = importlib.import_module(
    "EDHAwareFullInitTrainer"
)

# Use single-threaded augmentation for safe testing
trainer_module.get_allowed_n_proc_DA = lambda: 0


# ==================================================
# 2. INITIALIZE TRAINER
# ==================================================

print("\nInitializing EDH-aware trainer...")

trainer = get_trainer_from_args(
    "501",
    "2d",
    0,
    trainer_name="EDHAwareFullInitTrainer",
    device=torch.device("cuda")
)

trainer.initialize()

print("Trainer:", type(trainer).__name__)
print("Initialized:", trainer.was_initialized)
print("Learning rate:", trainer.initial_lr)
print("Network tensors:", len(trainer.network.state_dict()))


# ==================================================
# 3. CREATE DATALOADERS
# ==================================================

print("\nCreating training dataloaders...")

train_gen, val_gen = trainer.get_dataloaders()


# ==================================================
# 4. TEST TRAINING BATCHES
# ==================================================

print("\nTesting 10 training batches...")

edh_batches = 0
total_edh_pixels = 0

try:

    for i in range(10):

        batch = next(train_gen)

        print(f"\nBatch {i + 1}")
        print("Selected cases:", batch.get("keys", "Not available"))
        print("Available keys:", list(batch.keys()))

        # nnU-Net training target key
        if "target" not in batch:
            raise KeyError(
                "Training batch has no 'target' key. "
                f"Available keys: {list(batch.keys())}"
            )

        target = batch["target"]

        # Handle deep supervision
        if isinstance(target, (list, tuple)):
            targets = target
            print("Deep supervision targets:", len(targets))
            target = targets[0]

        target = torch.as_tensor(target)

        # Count EDH label 1
        edh_pixels = int((target == 1).sum().item())

        total_edh_pixels += edh_pixels

        if edh_pixels > 0:
            edh_batches += 1

        print("Target shape:", tuple(target.shape))
        print("EDH pixels:", edh_pixels)

        # Display labels actually present
        labels, counts = torch.unique(
            target,
            return_counts=True
        )

        print("Labels present:")

        for label, count in zip(labels.tolist(), counts.tolist()):
            print(f"  Label {label}: {count} pixels")


finally:

    # Close generators
    if hasattr(train_gen, "_finish"):
        train_gen._finish()

    if hasattr(val_gen, "_finish"):
        val_gen._finish()


# ==================================================
# 5. SAMPLING VERIFICATION SUMMARY
# ==================================================

print("\n========================================")
print("       EDH SAMPLING TEST RESULTS")
print("========================================")

print("Total batches tested: 10")
print("EDH-positive batches:", edh_batches)
print("Total EDH pixels:", total_edh_pixels)

percentage = edh_batches / 10 * 100

print("EDH-positive batch percentage:", f"{percentage:.1f}%")

if total_edh_pixels > 0:
    print("\nEDH SAMPLING VERIFICATION: PASSED")
else:
    print("\nEDH SAMPLING VERIFICATION: FAILED")
    print("No EDH pixels detected in tested batches.")
