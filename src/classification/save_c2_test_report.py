
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision.models import efficientnet_b0

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from src.classification.dataset import TBIHemoCTDataset
from src.classification.transforms import eval_transform


# ============================================================
# C2 FULL FINE-TUNED TEST EVALUATION
# ============================================================

TEST_CSV = (
    PROJECT_ROOT
    / "preprocessing/classification/prepared/test.csv"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models/classification/"
    "best_efficientnet_b0_c2_full_finetune_tbihemoct.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results/classification/c2_full_finetune_test"
)

CLASS_NAMES = [
    "epidural",
    "subdural",
    "subarachnoid",
    "intraparenchymal",
    "intraventricular",
]

BATCH_SIZE = 32

DEVICE = torch.device("cpu")

THRESHOLD = 0.5


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("C2 FULL FINE-TUNE - HELD-OUT TEST EVALUATION")
    print("=" * 70)

    print("\nDevice:", DEVICE)

    # --------------------------------------------------------
    # Load test dataset
    # --------------------------------------------------------

    print("\nLoading test dataset...")

    dataset = TBIHemoCTDataset(
        str(TEST_CSV),
        transform=eval_transform,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    print("Test samples:", len(dataset))

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print("\nLoading EfficientNet-B0...")

    model = efficientnet_b0(
        weights=None
    )

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(CLASS_NAMES),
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

    checkpoint_epoch = checkpoint.get(
        "epoch",
        np.nan,
    )

    print("Checkpoint epoch:", checkpoint_epoch)

    print(
        "Validation macro-F1:",
        checkpoint.get("val_macro_f1", "Not available"),
    )

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    print("\nEvaluating held-out test set...")

    all_labels = []
    all_probabilities = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            logits = model(images)

            probabilities = torch.sigmoid(logits)

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

            all_labels.append(
                labels.numpy()
            )

    y_true = np.concatenate(
        all_labels,
        axis=0,
    ).astype(int)

    y_prob = np.concatenate(
        all_probabilities,
        axis=0,
    )

    if len(y_true) != len(dataset):
        raise RuntimeError(
            "Prediction count does not match test dataset size."
        )

    y_pred = (
        y_prob >= THRESHOLD
    ).astype(int)

    # --------------------------------------------------------
    # Overall metrics
    # --------------------------------------------------------

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    micro_f1 = f1_score(
        y_true,
        y_pred,
        average="micro",
        zero_division=0,
    )

    macro_precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    macro_sensitivity = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    class_specificities = []
    per_class_rows = []

    # --------------------------------------------------------
    # Per-class metrics
    # --------------------------------------------------------

    for i, name in enumerate(CLASS_NAMES):

        tn, fp, fn, tp = confusion_matrix(
            y_true[:, i],
            y_pred[:, i],
            labels=[0, 1],
        ).ravel()

        specificity = (
            tn / (tn + fp)
            if (tn + fp) > 0
            else np.nan
        )

        sensitivity = (
            tp / (tp + fn)
            if (tp + fn) > 0
            else np.nan
        )

        precision = (
            tp / (tp + fp)
            if (tp + fp) > 0
            else 0.0
        )

        f1 = f1_score(
            y_true[:, i],
            y_pred[:, i],
            zero_division=0,
        )

        auroc = (
            roc_auc_score(
                y_true[:, i],
                y_prob[:, i],
            )
            if len(np.unique(y_true[:, i])) == 2
            else np.nan
        )

        auprc = (
            average_precision_score(
                y_true[:, i],
                y_prob[:, i],
            )
            if np.sum(y_true[:, i]) > 0
            else np.nan
        )

        class_specificities.append(specificity)

        per_class_rows.append({
            "class": name,
            "threshold": THRESHOLD,
            "f1": f1,
            "precision": precision,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "auroc": auroc,
            "auprc": auprc,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        })

    macro_specificity = float(
        np.nanmean(class_specificities)
    )

    macro_auroc = float(
        np.nanmean([
            row["auroc"]
            for row in per_class_rows
        ])
    )

    macro_auprc = float(
        np.nanmean([
            row["auprc"]
            for row in per_class_rows
        ])
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    overall = pd.DataFrame([{
        "model": "C2_full_finetune",
        "test_samples": len(y_true),
        "checkpoint_epoch": checkpoint_epoch,
        "threshold": THRESHOLD,
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "macro_precision": macro_precision,
        "macro_sensitivity": macro_sensitivity,
        "macro_specificity": macro_specificity,
        "macro_auroc": macro_auroc,
        "macro_auprc": macro_auprc,
    }])

    per_class = pd.DataFrame(per_class_rows)

    overall.to_csv(
        OUTPUT_DIR / "overall_metrics.csv",
        index=False,
    )

    per_class.to_csv(
        OUTPUT_DIR / "per_class_metrics.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("C2 HELD-OUT TEST RESULTS")
    print("=" * 70)

    print(
        overall.to_string(index=False)
    )

    print("\nPer-class results:")

    print(
        per_class.to_string(index=False)
    )

    print("\nSaved:")
    print(OUTPUT_DIR / "overall_metrics.csv")
    print(OUTPUT_DIR / "per_class_metrics.csv")

    print("\nC2 test evaluation complete.")


if __name__ == "__main__":
    main()
