
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from PIL import Image
from torchvision.models import efficientnet_b0

from src.classification.transforms import eval_transform


# ============================================================
# C1 EFFICIENTNET-B0: CLASS-SPECIFIC GRAD-CAM
# ============================================================

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models/classification/"
    "best_efficientnet_b0_frozen_tbihemoct.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results/classification/gradcam/c1_all_subtypes"
)

NUM_CLASSES = 5

CLASS_NAMES = [
    "epidural",
    "subdural",
    "subarachnoid",
    "intraparenchymal",
    "intraventricular",
]

DEVICE = torch.device("cpu")


def main():

    print("=" * 65)
    print("C1 EFFICIENTNET-B0 - CLASS-SPECIFIC GRAD-CAM")
    print("=" * 65)

    print("\nDevice:", DEVICE)

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print("\nLoading EfficientNet-B0...")

    model = efficientnet_b0(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        NUM_CLASSES,
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    print("Checkpoint epoch:", checkpoint.get("epoch", "Unknown"))

    # --------------------------------------------------------
    # Select CT image
    # --------------------------------------------------------

    print("\nEnter the path of a CT image:")

    image_path = input(
        "\nImage path: "
    ).strip().strip('"')

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    original_image = Image.open(
        image_path
    ).convert("L")

    input_tensor = eval_transform(
        original_image.convert("RGB")
    ).unsqueeze(0).to(DEVICE)

    # --------------------------------------------------------
    # Forward pass
    # --------------------------------------------------------

    print("\nRunning inference...")

    logits = model(input_tensor)

    probabilities = torch.sigmoid(
        logits
    )[0]

    print("\nSubtype probabilities:")

    for index, name in enumerate(CLASS_NAMES):
        print(
            f"{name:20s}: "
            f"{probabilities[index].item():.4f}"
        )

    # --------------------------------------------------------
    # Grad-CAM target layer
    # --------------------------------------------------------

    target_layer = model.features[-1]

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    original_width, original_height = original_image.size

    saved_count = 0

    # --------------------------------------------------------
    # Generate one CAM for each output
    # --------------------------------------------------------

    for class_index, class_name in enumerate(CLASS_NAMES):

        activations = []
        gradients = []

        def forward_hook(module, inputs, output):
            activations.append(output)

        def backward_hook(module, grad_input, grad_output):
            gradients.append(grad_output[0])

        forward_handle = target_layer.register_forward_hook(
            forward_hook
        )

        backward_handle = target_layer.register_full_backward_hook(
            backward_hook
        )

        model.zero_grad(set_to_none=True)

        class_score = model(input_tensor)[0, class_index]

        class_score.backward()

        activation = activations[0]
        gradient = gradients[0]

        weights = gradient.mean(
            dim=(2, 3),
            keepdim=True,
        )

        cam = (
            weights * activation
        ).sum(dim=1)

        cam = torch.relu(cam)

        cam = cam.squeeze().detach().cpu().numpy()

        cam -= cam.min()

        if cam.max() > 0:
            cam /= cam.max()

        cam_image = Image.fromarray(
            np.uint8(cam * 255)
        ).resize(
            (original_width, original_height),
            Image.Resampling.BILINEAR,
        )

        cam = np.asarray(cam_image) / 255.0

        # ----------------------------------------------------
        # Save visualization
        # ----------------------------------------------------

        fig, axes = plt.subplots(
            1, 3,
            figsize=(15, 5),
        )

        axes[0].imshow(
            original_image,
            cmap="gray",
        )

        axes[0].set_title("Original CT")

        axes[1].imshow(
            original_image,
            cmap="gray",
        )

        axes[1].imshow(
            cam,
            cmap="jet",
            alpha=0.45,
        )

        axes[1].set_title(
            f"Grad-CAM: {class_name}"
        )

        axes[2].imshow(
            cam,
            cmap="jet",
        )

        axes[2].set_title(
            "Activation Map"
        )

        for axis in axes:
            axis.axis("off")

        fig.suptitle(
            f"{class_name.upper()} | "
            f"Probability: {probabilities[class_index].item():.4f}",
            fontsize=13,
        )

        plt.tight_layout()

        output_path = (
            OUTPUT_DIR
            / f"gradcam_{class_name}.png"
        )

        plt.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight",
        )

        plt.close(fig)

        forward_handle.remove()
        backward_handle.remove()

        saved_count += 1

        print(
            f"Saved: {output_path}"
        )

    print("\n" + "=" * 65)
    print("GRAD-CAM GENERATION COMPLETE")
    print("=" * 65)

    print("Total subtype maps:", saved_count)
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
