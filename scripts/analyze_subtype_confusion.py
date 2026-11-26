
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


# ============================================================
# V2 U-NET PIXEL-LEVEL SUBTYPE CONFUSION ANALYSIS
# MBH-Seg25 | Held-out test set
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SPLIT_CSV = (
    ROOT / "preprocessing" / "segmentation"
    / "mbh_seg25_split.csv"
)

CHECKPOINT = (
    ROOT / "models" / "segmentation"
    / "small_unet_mbh_seg25_v2_resumed_best.pt"
)

OUTPUT_DIR = ROOT / "results" / "segmentation"
PLOT_DIR = OUTPUT_DIR / "plots"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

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

device = torch.device("cpu")


# ============================================================
# MODEL ARCHITECTURE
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

        self.up3 = nn.ConvTranspose2d(96, 64, 2, stride=2)
        self.dec3 = DoubleConv(128, 64)

        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = DoubleConv(64, 32)

        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = DoubleConv(32, 16)

        self.final = nn.Conv2d(16, NUM_CLASSES, 1)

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
# LOAD CHECKPOINT
# ============================================================

def load_model():

    print("Loading V2 U-Net checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    model = SmallUNet().to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Checkpoint epoch:", checkpoint.get("epoch"))
    print(
        "Validation Dice:",
        checkpoint.get("mean_fg_dice")
    )

    return model


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image):

    low, high = np.percentile(image, [1, 99])

    if high > low:
        image = (
            np.clip(image, low, high) - low
        ) / (high - low)
    else:
        image = np.zeros_like(
            image, dtype=np.float32
        )

    tensor = torch.from_numpy(
        image.copy()
    ).float()[None, None]

    tensor = F.interpolate(
        tensor,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False,
    )

    return tensor


def preprocess_mask(mask):

    tensor = torch.from_numpy(
        mask.copy()
    ).float()[None, None]

    tensor = F.interpolate(
        tensor,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="nearest",
    )

    return tensor[0, 0].long().numpy()


# ============================================================
# MAIN CONFUSION MATRIX CALCULATION
# ============================================================

def main():

    print("=" * 65)
    print("V2 U-NET PIXEL-LEVEL CONFUSION ANALYSIS")
    print("=" * 65)

    model = load_model()

    split = pd.read_csv(SPLIT_CSV)

    test_cases = split[
        split["split"].str.strip() == "test"
    ]

    print("Held-out test cases:", len(test_cases))

    confusion = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=np.int64,
    )

    total_slices = 0

    with torch.inference_mode():

        for _, row in test_cases.iterrows():

            case_id = row["case_id"]

            image_path = Path(row["image_path"])
            mask_path = Path(row["annot_3_path"])

            image = nib.load(
                str(image_path)
            ).get_fdata(dtype=np.float32)

            mask = np.rint(
                nib.load(str(mask_path)).get_fdata(
                    dtype=np.float32
                )
            ).astype(np.int64)

            if image.shape != mask.shape:
                raise ValueError(
                    f"Shape mismatch: {case_id}"
                )

            print(
                f"Processing {case_id} "
                f"({image.shape[2]} slices)"
            )

            for z in range(image.shape[2]):

                image_slice = image[:, :, z]
                mask_slice = mask[:, :, z]

                if np.any(
                    (mask_slice < 0) |
                    (mask_slice >= NUM_CLASSES)
                ):
                    raise ValueError(
                        f"Invalid labels in {case_id}, slice {z}"
                    )

                image_tensor = preprocess_image(
                    image_slice
                )

                target = preprocess_mask(
                    mask_slice
                )

                logits = model(image_tensor)

                prediction = (
                    logits.argmax(dim=1)[0]
                    .cpu().numpy()
                )

                # Rows = ground truth
                # Columns = predicted class
                encoded = (
                    target.ravel() * NUM_CLASSES
                    + prediction.ravel()
                )

                counts = np.bincount(
                    encoded,
                    minlength=NUM_CLASSES ** 2,
                )

                confusion += counts.reshape(
                    NUM_CLASSES, NUM_CLASSES
                )

                total_slices += 1

    # ========================================================
    # SAVE RAW CONFUSION MATRIX
    # ========================================================

    raw_df = pd.DataFrame(
        confusion,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )

    raw_df.index.name = "Ground_Truth"

    raw_path = (
        OUTPUT_DIR / "v2_pixel_confusion_matrix.csv"
    )

    raw_df.to_csv(raw_path)

    # ========================================================
    # ROW-NORMALIZED CONFUSION MATRIX
    # ========================================================

    row_totals = confusion.sum(axis=1, keepdims=True)

    normalized = np.divide(
        confusion,
        row_totals,
        out=np.zeros_like(
            confusion, dtype=np.float64
        ),
        where=row_totals != 0,
    )

    normalized_df = pd.DataFrame(
        normalized,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )

    normalized_df.index.name = "Ground_Truth"

    normalized_path = (
        OUTPUT_DIR / "v2_pixel_confusion_normalized.csv"
    )

    normalized_df.to_csv(normalized_path)

    # ========================================================
    # SUBTYPE METRICS FROM CONFUSION MATRIX
    # ========================================================

    metric_records = []

    for c, name in enumerate(CLASS_NAMES):

        tp = int(confusion[c, c])

        fn = int(confusion[c, :].sum() - tp)
        fp = int(confusion[:, c].sum() - tp)

        dice_denominator = 2 * tp + fp + fn

        dice = (
            2 * tp / dice_denominator
            if dice_denominator else np.nan
        )

        sensitivity = (
            tp / (tp + fn)
            if tp + fn else np.nan
        )

        precision = (
            tp / (tp + fp)
            if tp + fp else np.nan
        )

        metric_records.append({
            "class": name,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Dice": dice,
            "Sensitivity": sensitivity,
            "Precision": precision,
        })

    metric_df = pd.DataFrame(metric_records)

    metric_path = (
        OUTPUT_DIR / "v2_confusion_derived_metrics.csv"
    )

    metric_df.to_csv(metric_path, index=False)

    # ========================================================
    # PLOT ROW-NORMALIZED CONFUSION MATRIX
    # ========================================================

    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(
        normalized,
        interpolation="nearest",
        vmin=0,
        vmax=1,
        cmap="Blues",
    )

    ax.set_title(
        "V2 U-Net: Pixel-Level Subtype Confusion Matrix",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_xlabel("Predicted Subtype")
    ax.set_ylabel("Ground Truth Subtype")

    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))

    ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="right")
    ax.set_yticklabels(CLASS_NAMES)

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):

            value = normalized[i, j]

            ax.text(
                j, i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=(
                    "white" if value > 0.5 else "black"
                ),
            )

    fig.colorbar(
        im,
        ax=ax,
        label="Proportion of Ground-Truth Pixels",
    )

    fig.tight_layout()

    plot_path = (
        PLOT_DIR / "v2_pixel_subtype_confusion.png"
    )

    fig.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print("\nTotal evaluated slices:", total_slices)

    print("\nRAW CONFUSION MATRIX")
    print(raw_df.to_string())

    print("\nROW-NORMALIZED CONFUSION MATRIX")
    print(
        normalized_df.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nCONFUSION-DERIVED METRICS")
    print(
        metric_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nSaved files:")
    print(raw_path)
    print(normalized_path)
    print(metric_path)
    print(plot_path)

    print("\nConfusion analysis completed.")


if __name__ == "__main__":
    main()
