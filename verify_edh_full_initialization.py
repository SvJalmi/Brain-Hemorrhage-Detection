
import torch
from nnunetv2.run.run_training import get_trainer_from_args

BASELINE_PATH = (
    r"nnunet\nnUNet_results\Dataset501_MBHSeg25"
    r"\nnUNetTrainer__nnUNetPlans__2d\fold_0\checkpoint_best.pth"
)

print("1. Loading baseline checkpoint...")

checkpoint = torch.load(
    BASELINE_PATH,
    map_location="cpu",
    weights_only=False
)

baseline_weights = checkpoint["network_weights"]

print("Baseline checkpoint loaded.")
print("Baseline tensors:", len(baseline_weights))

print("\n2. Creating custom trainer...")

trainer = get_trainer_from_args(
    "501",
    "2d",
    0,
    trainer_name="EDHWeightedFullInitTrainer",
    device=torch.device("cuda")
)

print("\n3. Initializing network and loading baseline weights...")

trainer.initialize()

network = trainer.network

if hasattr(network, "_orig_mod"):
    network = network._orig_mod

loaded_weights = network.state_dict()

print("\n4. Comparing network parameters...")

missing = set(baseline_weights) - set(loaded_weights)
unexpected = set(loaded_weights) - set(baseline_weights)

print("Baseline tensors:", len(baseline_weights))
print("Loaded tensors:", len(loaded_weights))
print("Missing keys:", len(missing))
print("Unexpected keys:", len(unexpected))

max_difference = 0.0
different_tensors = 0

for key, original in baseline_weights.items():

    if key not in loaded_weights:
        continue

    difference = (
        original.detach().cpu().float()
        - loaded_weights[key].detach().cpu().float()
    ).abs().max().item()

    max_difference = max(max_difference, difference)

    if difference != 0:
        different_tensors += 1

print("Maximum parameter difference:", max_difference)
print("Different tensors:", different_tensors)

print("\n5. Checking segmentation heads...")

head_keys = [
    key for key in baseline_weights
    if ".seg_layers." in key
]

print("Segmentation head tensors:", len(head_keys))

for key in head_keys:

    difference = (
        baseline_weights[key].detach().cpu().float()
        - loaded_weights[key].detach().cpu().float()
    ).abs().max().item()

    print(f"{key}: difference = {difference}")

print("\n6. Checking optimizer and learning rate...")

print("Optimizer:", type(trainer.optimizer).__name__)
print(
    "Learning rate:",
    trainer.optimizer.param_groups[0]["lr"]
)

print("Loss:", type(trainer.loss).__name__)

print("\n========== VERIFICATION SUMMARY ==========")

print("Missing keys:", len(missing))
print("Unexpected keys:", len(unexpected))
print("Maximum difference:", max_difference)
print("Different tensors:", different_tensors)

print("\nVerification completed. No training was started.")
