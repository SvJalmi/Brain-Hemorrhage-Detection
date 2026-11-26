
from pathlib import Path
import csv

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

# Challenging held-out test case
CASE_ID = "ID_9cc1c1a0_ID_8fb44d82d0"

CHECKPOINT = (
    ROOT / "models" / "segmentation"
    / "small_unet_mbh_seg25_v2_resumed_best.pt"
)

SPLIT_CSV = (
    ROOT / "preprocessing" / "segmentation"
    / "mbh_seg25_split.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "segmentation"
    / "visualizations"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 256
NUM_CLASSES = 6

CLASS_NAMES = [
    "Background",
    "EDH",
    "IPH",
    "IVH",
    "SAH",
    "SDH",
]

COLORS = [
    "#000000",
    "#e53935",
    "#ff9800",
    "#2196f3",
    "#4caf50",
    "#9c27b0",
]

DEVICE = torch.device("cpu")


# ============================================================
# V2 U-NET ARCHITECTURE
# ============================================================

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels, out_channels,
                3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.enc1 = DoubleConv(1, 16)
        self.enc2 = DoubleConv(16, 32)
        self.enc3 = DoubleConv(32, 64)

        self.bottleneck = DoubleConv(64, 96)
        self.pool = nn.MaxPool2d(2)

        self.up3 = nn.ConvTranspose2d(
            96, 64, 2, stride=2
        )
        self.dec3 = DoubleConv(128, 64)

        self.up2 = nn.ConvTranspose2d(
            64, 32, 2, stride=2
        )
        self.dec2 = DoubleConv(64, 32)

        self.up1 = nn.ConvTranspose2d(
            32, 16, 2, stride=2
        )
        self.dec1 = DoubleConv(32, 16)

        self.final = nn.Conv2d(
            16, NUM_CLASSES, 1
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        b = self.bottleneck(self.pool(e3))

        d3 = self.dec3(
            torch.cat([self.up3(b), e3], dim=1)
        )

        d2 = self.dec2(
            torch.cat([self.up2(d3), e2], dim=1)
        )

        d1 = self.dec1(
            torch.cat([self.up1(d2), e1], dim=1)
        )

        return self.final(d1)


# ============================================================
# V2 PREPROCESSING
# ============================================================

def preprocess_slice(image_slice, label_slice):

    image = image_slice.astype(np.float32)

    low, high = np.percentile(image, [1, 99])

    if high > low:
        image = (
            np.clip(image, low, high) - low
        ) / (high - low)
    else:
        image = np.zeros_like(
            image, dtype=np.float32
        )

    image_tensor = torch.from_numpy(
        image.copy()
    ).float()[None, None]

    image_tensor = F.interpolate(
        image_tensor,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False,
    )

    label = np.rint(
        label_slice
    ).astype(np.int64)

    if np.any(
        (label < 0) | (label >= NUM_CLASSES)
    ):
        raise ValueError(
            f"Invalid labels: {np.unique(label)}"
        )

    label_tensor = torch.from_numpy(
        label.copy()
    ).float()[None, None]

    label_tensor = F.interpolate(
        label_tensor,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="nearest",
    )[0, 0].long()

    return image_tensor, label_tensor


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(target, prediction, class_id):

    truth = target == class_id
    guess = prediction == class_id

    tp = int(np.logical_and(truth, guess).sum())
    fp = int(np.logical_and(~truth, guess).sum())
    fn = int(np.logical_and(truth, ~guess).sum())

    dice_den = 2 * tp + fp + fn
    iou_den = tp + fp + fn

    dice = (
        2 * tp / dice_den
        if dice_den else np.nan
    )

    iou = (
        tp / iou_den
        if iou_den else np.nan
    )

    sensitivity = (
        tp / (tp + fn)
        if tp + fn else np.nan
    )

    precision = (
        tp / (tp + fp)
        if tp + fp else np.nan
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Dice": dice,
        "IoU": iou,
        "Sensitivity": sensitivity,
        "Precision": precision,
        "Reference_pixels": int(truth.sum()),
        "Predicted_pixels": int(guess.sum()),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    torch.set_num_threads(4)

    print("Device:", DEVICE)
    print("Loading V2 checkpoint...")

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )

    model = SmallUNet().to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(
        "Checkpoint epoch:",
        checkpoint.get("epoch", "Unknown")
    )

    print(
        "Validation Dice:",
        checkpoint.get("mean_fg_dice", "Unknown")
    )

    # --------------------------------------------------------
    # LOAD TEST CASE
    # --------------------------------------------------------

    with open(
        SPLIT_CSV,
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        rows = list(csv.DictReader(f))

    matches = [
        row for row in rows
        if row["case_id"].strip() == CASE_ID
        and row["split"].strip() == "test"
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one test case for {CASE_ID}, "
            f"found {len(matches)}"
        )

    row = matches[0]

    image = nib.load(
        str(row["image_path"])
    ).get_fdata(dtype=np.float32)

    label = np.rint(
        nib.load(
            str(row["annot_3_path"])
        ).get_fdata(dtype=np.float32)
    ).astype(np.int64)

    if image.shape != label.shape:
        raise ValueError(
            "Image and annotation shapes differ."
        )

    print("Test case:", CASE_ID)
    print("Volume shape:", image.shape)

    # --------------------------------------------------------
    # SELECT IVH-POSITIVE SLICE
    # Largest reference IVH lesion area.
    # Selection is independent of model performance.
    # --------------------------------------------------------

    best_reference_area = 0
    best_slice = None
    best_data = None

    print("\nSearching for largest IVH reference slice...")

    with torch.inference_mode():

        for z in range(image.shape[2]):

            image_tensor, target_tensor = preprocess_slice(
                image[:, :, z],
                label[:, :, z],
            )

            target = target_tensor.numpy()

            ivh_reference_pixels = int(
                np.sum(target == 3)
            )

            if ivh_reference_pixels > best_reference_area:

                logits = model(
                    image_tensor.to(DEVICE)
                )

                prediction = (
                    logits.argmax(dim=1)[0]
                    .cpu().numpy()
                )

                best_reference_area = ivh_reference_pixels
                best_slice = z

                best_data = (
                    image_tensor[0, 0].numpy(),
                    target.copy(),
                    prediction.copy(),
                )

            if (z + 1) % 10 == 0:
                print(
                    f"Checked slice {z + 1}/"
                    f"{image.shape[2]}"
                )

    if best_data is None:
        raise RuntimeError(
            "No IVH-positive reference slice found."
        )

    ct, ground_truth, prediction = best_data

    print("\nSelected slice:", best_slice)
    print("Reference IVH pixels:", best_reference_area)

    # --------------------------------------------------------
    # SLICE-LEVEL METRICS
    # --------------------------------------------------------

    print("\n========== SELECTED SLICE METRICS ==========")

    for class_id in range(1, NUM_CLASSES):

        metrics = calculate_metrics(
            ground_truth,
            prediction,
            class_id,
        )

        print(
            f"{CLASS_NAMES[class_id]} | "
            f"Reference: {metrics['Reference_pixels']} | "
            f"Prediction: {metrics['Predicted_pixels']} | "
            f"TP: {metrics['TP']} | "
            f"FP: {metrics['FP']} | "
            f"FN: {metrics['FN']} | "
            f"Dice: {metrics['Dice']:.4f}"
            if not np.isnan(metrics["Dice"])
            else (
                f"{CLASS_NAMES[class_id]} | "
                "No reference or predicted pixels"
            )
        )

    # --------------------------------------------------------
    # OVERLAY MASKS
    # --------------------------------------------------------

    overlay_cmap = ListedColormap(
        COLORS[1:]
    )

    gt_mask = np.ma.masked_where(
        ground_truth == 0,
        ground_truth - 1,
    )

    pred_mask = np.ma.masked_where(
        prediction == 0,
        prediction - 1,
    )

    # --------------------------------------------------------
    # ERROR MAP
    # --------------------------------------------------------

    # 0 = background
    # 1 = correct subtype prediction
    # 2 = missed reference pixels
    # 3 = false-positive foreground
    # 4 = incorrect subtype prediction

    error_map = np.zeros_like(
        ground_truth,
        dtype=np.uint8,
    )

    gt_fg = ground_truth > 0
    pred_fg = prediction > 0

    correct = (
        (ground_truth == prediction)
        & gt_fg
    )

    missed = (
        gt_fg & ~pred_fg
    )

    false_positive = (
        ~gt_fg & pred_fg
    )

    wrong_subtype = (
        gt_fg
        & pred_fg
        & (ground_truth != prediction)
    )

    error_map[correct] = 1
    error_map[missed] = 2
    error_map[false_positive] = 3
    error_map[wrong_subtype] = 4

    error_cmap = ListedColormap([
        "#000000",
        "#2ca02c",
        "#e53935",
        "#2196f3",
        "#ff9800",
    ])

    # --------------------------------------------------------
    # FOUR-PANEL VISUALIZATION
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1, 4,
        figsize=(18, 6),
    )

    fig.patch.set_facecolor("white")

    axes[0].imshow(
        ct,
        cmap="gray",
        vmin=0,
        vmax=1,
    )

    axes[0].set_title(
        "Original CT",
        fontsize=13,
        fontweight="bold",
    )

    axes[1].imshow(
        ct,
        cmap="gray",
        vmin=0,
        vmax=1,
    )

    axes[1].imshow(
        gt_mask,
        cmap=overlay_cmap,
        vmin=0,
        vmax=4,
        alpha=0.65,
        interpolation="nearest",
    )

    axes[1].set_title(
        "Ground Truth Overlay",
        fontsize=13,
        fontweight="bold",
    )

    axes[2].imshow(
        ct,
        cmap="gray",
        vmin=0,
        vmax=1,
    )

    axes[2].imshow(
        pred_mask,
        cmap=overlay_cmap,
        vmin=0,
        vmax=4,
        alpha=0.65,
        interpolation="nearest",
    )

    axes[2].set_title(
        "V2 Prediction Overlay",
        fontsize=13,
        fontweight="bold",
    )

    axes[3].imshow(
        error_map,
        cmap=error_cmap,
        vmin=0,
        vmax=4,
        interpolation="nearest",
    )

    axes[3].set_title(
        "Segmentation Error Map",
        fontsize=13,
        fontweight="bold",
    )

    for ax in axes:
        ax.axis("off")

    subtype_legend = [
        Patch(
            facecolor=COLORS[i],
            label=CLASS_NAMES[i],
        )
        for i in range(1, NUM_CLASSES)
    ]

    fig.legend(
        handles=subtype_legend,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.065),
    )

    error_legend = [
        Patch(facecolor="#2ca02c", label="Correct"),
        Patch(facecolor="#e53935", label="Missed"),
        Patch(facecolor="#2196f3", label="False Positive"),
        Patch(facecolor="#ff9800", label="Wrong Subtype"),
    ]

    fig.legend(
        handles=error_legend,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.015),
    )

    fig.suptitle(
        f"MBH-Seg25 | V2 U-Net | Test Case: {CASE_ID}\n"
        f"IVH-positive slice: {best_slice}",
        fontsize=14,
        fontweight="bold",
    )

    plt.tight_layout(
        rect=[0, 0.16, 1, 0.88]
    )

    # --------------------------------------------------------
    # SAVE FIGURE
    # --------------------------------------------------------

    output_path = (
        OUTPUT_DIR
        / f"v2_test_{CASE_ID}_slice_{best_slice}_IVH_failure.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print("\nIVH failure visualization saved:")
    print(output_path)


if __name__ == "__main__":
    main()
