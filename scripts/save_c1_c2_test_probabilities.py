
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision.models import efficientnet_b0
from sklearn.metrics import roc_auc_score, average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.dataset import TBIHemoCTDataset
from src.classification.transforms import eval_transform

TEST_CSV = (
    PROJECT_ROOT / "preprocessing/classification/prepared/test.csv"
)

CHECKPOINTS = {
    "C1": PROJECT_ROOT / "models/classification/"
          "best_efficientnet_b0_frozen_tbihemoct.pth",

    "C2": PROJECT_ROOT / "models/classification/"
          "best_efficientnet_b0_c2_full_finetune_tbihemoct.pth",
}

OUTPUT_DIR = (
    PROJECT_ROOT / "results/classification/c1_c2_probabilities"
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


def load_model(checkpoint_path):

    model = efficientnet_b0(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(CLASS_NAMES),
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model, checkpoint


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(4)

    print("=" * 65)
    print("C1 AND C2 TEST PROBABILITY EXTRACTION")
    print("=" * 65)

    print("Device:", DEVICE)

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

    all_labels = []
    all_probabilities = {}

    for model_name, checkpoint_path in CHECKPOINTS.items():

        print(f"\nLoading {model_name} checkpoint...")

        model, checkpoint = load_model(checkpoint_path)

        print("Checkpoint epoch:", checkpoint.get("epoch", "Unknown"))

        probabilities_list = []
        labels_list = []

        print(f"Running {model_name} inference...")

        with torch.no_grad():

            for batch_index, (images, labels) in enumerate(loader):

                logits = model(images.to(DEVICE))

                probabilities = torch.sigmoid(logits)

                probabilities_list.append(
                    probabilities.cpu().numpy()
                )

                labels_list.append(labels.numpy())

                if (batch_index + 1) % 20 == 0:
                    print(
                        f"  Processed batches: "
                        f"{batch_index + 1}/{len(loader)}"
                    )

        y_true = np.concatenate(labels_list, axis=0).astype(np.int8)

        y_prob = np.concatenate(probabilities_list, axis=0)

        if len(y_true) != len(dataset):
            raise RuntimeError(
                f"{model_name}: incorrect prediction count."
            )

        if not np.isfinite(y_prob).all():
            raise RuntimeError(
                f"{model_name}: probabilities contain invalid values."
            )

        if y_prob.min() < 0 or y_prob.max() > 1:
            raise RuntimeError(
                f"{model_name}: probabilities outside [0, 1]."
            )

        if model_name == "C1":
            all_labels = y_true
        else:
            if not np.array_equal(all_labels, y_true):
                raise RuntimeError(
                    "C1 and C2 ground-truth labels do not match."
                )

        all_probabilities[model_name] = y_prob

        output_file = OUTPUT_DIR / f"{model_name}_test_probabilities.npz"

        np.savez_compressed(
            output_file,
            y_true=y_true,
            y_prob=y_prob,
            class_names=np.array(CLASS_NAMES),
        )

        print("Saved:", output_file)
        print("Probability shape:", y_prob.shape)

        del model

    # --------------------------------------------------
    # VERIFY ROC-AUC AND AUPRC AGAINST EXISTING REPORTS
    # --------------------------------------------------

    print("\nVERIFYING RECOVERED METRICS")
    print("=" * 65)

    verification_rows = []

    for model_name in ["C1", "C2"]:

        y_prob = all_probabilities[model_name]

        auc_values = []
        ap_values = []

        for i, class_name in enumerate(CLASS_NAMES):

            auc = roc_auc_score(
                all_labels[:, i],
                y_prob[:, i],
            )

            ap = average_precision_score(
                all_labels[:, i],
                y_prob[:, i],
            )

            auc_values.append(auc)
            ap_values.append(ap)

            verification_rows.append({
                "model": model_name,
                "class": class_name,
                "AUROC": auc,
                "AUPRC": ap,
            })

        print(f"\n{model_name}")
        print("Macro AUROC:", round(float(np.mean(auc_values)), 6))
        print("Macro AUPRC:", round(float(np.mean(ap_values)), 6))

    verification = pd.DataFrame(verification_rows)

    verification.to_csv(
        OUTPUT_DIR / "probability_metric_verification.csv",
        index=False,
    )

    print("\nSaved metric verification CSV.")

    print("\nAll probability files saved successfully.")
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
