
from pathlib import Path
import csv

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------
# PATHS AND CONFIGURATION
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

SPLIT_CSV = ROOT / "preprocessing" / "segmentation" / "mbh_seg25_split.csv"

CHECKPOINT = (
    ROOT / "models" / "segmentation"
    / "small_unet_mbh_seg25_v2_resumed_best.pt"
)

RESULTS_DIR = ROOT / "results" / "segmentation"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_CSV = RESULTS_DIR / "small_unet_v2_resumed_test_metrics.csv"
CASE_CSV = RESULTS_DIR / "small_unet_v2_resumed_test_case_metrics.csv"

IMAGE_SIZE = 256
NUM_CLASSES = 6

CLASS_NAMES = [
    "background",
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
]

DEVICE = torch.device("cpu")


# ------------------------------------------------------------
# MODEL: SAME ARCHITECTURE AS V2
# ------------------------------------------------------------

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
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

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.final(d1)


# ------------------------------------------------------------
# PREPROCESSING: MATCH V2 TRAINING EXACTLY
# ------------------------------------------------------------

def preprocess_slice(image_slice, label_slice):
    image = image_slice.astype(np.float32)

    low, high = np.percentile(image, [1, 99])

    if high > low:
        image = (np.clip(image, low, high) - low) / (high - low)
    else:
        image = np.zeros_like(image, dtype=np.float32)

    image_tensor = torch.from_numpy(image.copy()).float()[None, None]
    image_tensor = F.interpolate(
        image_tensor,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False,
    )

    label = np.rint(label_slice).astype(np.int64)

    if np.any((label < 0) | (label >= NUM_CLASSES)):
        raise ValueError(f"Invalid labels found: {np.unique(label)}")

    label_tensor = torch.from_numpy(label.copy()).float()[None, None]
    label_tensor = F.interpolate(
        label_tensor,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="nearest",
    )[0, 0].long()

    return image_tensor, label_tensor


# ------------------------------------------------------------
# METRICS
# ------------------------------------------------------------

def calculate_metrics(counts):
    rows = []

    for class_id in range(1, NUM_CLASSES):
        tp, fp, fn = counts[class_id]

        dice_den = 2 * tp + fp + fn
        iou_den = tp + fp + fn
        sensitivity_den = tp + fn
        precision_den = tp + fp

        dice = 2 * tp / dice_den if dice_den else np.nan
        iou = tp / iou_den if iou_den else np.nan
        sensitivity = (
            tp / sensitivity_den if sensitivity_den else np.nan
        )
        precision = tp / precision_den if precision_den else np.nan

        rows.append({
            "class": CLASS_NAMES[class_id],
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "Dice": dice,
            "IoU": iou,
            "Sensitivity": sensitivity,
            "Precision": precision,
        })

    return rows


def update_counts(counts, prediction, target):
    for class_id in range(NUM_CLASSES):
        truth = target == class_id
        guess = prediction == class_id

        counts[class_id, 0] += np.logical_and(truth, guess).sum()
        counts[class_id, 1] += np.logical_and(~truth, guess).sum()
        counts[class_id, 2] += np.logical_and(truth, ~guess).sum()


# ------------------------------------------------------------
# MAIN TEST EVALUATION
# ------------------------------------------------------------

def main():
    torch.set_num_threads(4)

    print("Device:", DEVICE)
    print("Loading checkpoint:", CHECKPOINT)

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    try:
        checkpoint = torch.load(
            CHECKPOINT, map_location=DEVICE, weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(CHECKPOINT, map_location=DEVICE)

    model = SmallUNet().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Checkpoint epoch:", checkpoint.get("epoch", "Unknown"))
    print("Checkpoint validation Dice:",
          checkpoint.get("mean_fg_dice", "Unknown"))

    with open(SPLIT_CSV, "r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    test_cases = [
        row for row in rows
        if row["split"].strip() == "test"
    ]

    print("Test cases:", len(test_cases))
    print("Evaluating every slice using annotator 3...")

    overall_counts = np.zeros(
        (NUM_CLASSES, 3), dtype=np.int64
    )

    case_results = []

    with torch.inference_mode():
        for case_index, row in enumerate(test_cases, start=1):
            case_id = row["case_id"]

            image_path = Path(row["image_path"])
            label_path = Path(row["annot_3_path"])

            if not image_path.exists() or not label_path.exists():
                raise FileNotFoundError(
                    f"Missing data for case {case_id}"
                )

            image = nib.load(str(image_path)).get_fdata(
                dtype=np.float32
            )
            label = np.rint(
                nib.load(str(label_path)).get_fdata(
                    dtype=np.float32
                )
            ).astype(np.int64)

            if image.shape != label.shape:
                raise ValueError(
                    f"Shape mismatch in case {case_id}: "
                    f"{image.shape} vs {label.shape}"
                )

            case_counts = np.zeros(
                (NUM_CLASSES, 3), dtype=np.int64
            )

            for z in range(image.shape[2]):
                image_tensor, label_tensor = preprocess_slice(
                    image[:, :, z],
                    label[:, :, z],
                )

                image_tensor = image_tensor.to(DEVICE)
                prediction = model(image_tensor).argmax(dim=1)[0]

                update_counts(
                    case_counts,
                    prediction.cpu().numpy(),
                    label_tensor.numpy(),
                )

            overall_counts += case_counts

            case_metrics = calculate_metrics(case_counts)

            for metric in case_metrics:
                case_results.append({
                    "case_id": case_id,
                    "class": metric["class"],
                    "TP": metric["TP"],
                    "FP": metric["FP"],
                    "FN": metric["FN"],
                    "Dice": metric["Dice"],
                    "IoU": metric["IoU"],
                    "Sensitivity": metric["Sensitivity"],
                    "Precision": metric["Precision"],
                })

            print(
                f"[{case_index}/{len(test_cases)}] "
                f"{case_id} | slices: {image.shape[2]}"
            )

    # Save per-case results.
    case_fields = [
        "case_id", "class", "TP", "FP", "FN",
        "Dice", "IoU", "Sensitivity", "Precision",
    ]

    with open(CASE_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=case_fields)
        writer.writeheader()
        writer.writerows(case_results)

    # Save aggregate test metrics.
    summary = calculate_metrics(overall_counts)

    summary_fields = [
        "class", "TP", "FP", "FN",
        "Dice", "IoU", "Sensitivity", "Precision",
    ]

    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary)

    print("\n========== V2 HELD-OUT TEST RESULTS ==========")
    print("Cases evaluated:", len(test_cases))

    for metric in summary:
        print(
            f"{metric['class']:20s} "
            f"Dice={metric['Dice']:.4f} "
            f"IoU={metric['IoU']:.4f} "
            f"Sensitivity={metric['Sensitivity']:.4f} "
            f"Precision={metric['Precision']:.4f}"
        )

    print("\nSaved aggregate metrics:", SUMMARY_CSV)
    print("Saved per-case metrics:", CASE_CSV)
    print("Evaluation completed.")


if __name__ == "__main__":
    main()
