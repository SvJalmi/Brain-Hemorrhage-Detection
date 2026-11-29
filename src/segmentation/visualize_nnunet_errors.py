

from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/imagesTr"
GT_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/labelsTr"
PRED_DIR = ROOT / "results/segmentation/nnunet_fold0_validation"

OUTPUT_DIR = ROOT / "results/segmentation/nnunet_error_visualizations_corrected"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CASES = ["case_0005", "case_0034", "case_0068"]

CLASSES = {
    1: "Epidural",
    2: "Intraparenchymal",
    3: "Intraventricular",
    4: "Subarachnoid",
    5: "Subdural",
}

def normalize_ct(image):
    image = image.astype(np.float32)
    low, high = np.percentile(image, [1, 99])
    if high <= low:
        return image
    return np.clip((image - low) / (high - low), 0, 1)

def error_overlay(ct, gt, pred, label, ax):
    gt_mask = gt == label
    pred_mask = pred == label

    tp = gt_mask & pred_mask
    fp = ~gt_mask & pred_mask
    fn = gt_mask & ~pred_mask

    overlay = np.zeros((*gt.shape, 3), dtype=np.float32)
    overlay[tp] = [0, 1, 0]
    overlay[fp] = [1, 0, 0]
    overlay[fn] = [0, 0.3, 1]

    ax.imshow(ct.T, cmap="gray", origin="lower")
    ax.imshow(overlay.transpose(1, 0, 2), origin="lower", alpha=0.8)

    ax.set_title(
        f"{CLASSES[label]}\n"
        f"TP={int(tp.sum())} | FP={int(fp.sum())} | FN={int(fn.sum())}",
        fontsize=9
    )
    ax.axis("off")

def main():
    for case_id in CASES:
        image_path = IMAGE_DIR / f"{case_id}_0000.nii.gz"
        gt_path = GT_DIR / f"{case_id}.nii.gz"
        pred_path = PRED_DIR / f"{case_id}.nii.gz"

        for path in [image_path, gt_path, pred_path]:
            if not path.exists():
                raise FileNotFoundError(path)

        image = np.asarray(nib.load(str(image_path)).dataobj)
        gt = np.asarray(nib.load(str(gt_path)).dataobj)
        pred = np.asarray(nib.load(str(pred_path)).dataobj)

        if image.shape != gt.shape or gt.shape != pred.shape:
            raise ValueError(f"Shape mismatch: {case_id}")

        combined = (gt > 0) | (pred > 0)
        slice_scores = combined.sum(axis=(0, 1))
        slice_index = int(np.argmax(slice_scores))

        ct = normalize_ct(image[:, :, slice_index])
        gt_slice = gt[:, :, slice_index]
        pred_slice = pred[:, :, slice_index]

        fig, axes = plt.subplots(2, 4, figsize=(18, 10))
        fig.suptitle(
            f"{case_id} | Axial slice {slice_index}",
            fontsize=15
        )

        axes[0, 0].imshow(ct.T, cmap="gray", origin="lower")
        axes[0, 0].set_title("Original CT")

        axes[0, 1].imshow(ct.T, cmap="gray", origin="lower")
        axes[0, 1].imshow(
            gt_slice.T, cmap="nipy_spectral",
            vmin=0, vmax=5, alpha=0.65, origin="lower"
        )
        axes[0, 1].set_title("Ground Truth")

        axes[0, 2].imshow(ct.T, cmap="gray", origin="lower")
        axes[0, 2].imshow(
            pred_slice.T, cmap="nipy_spectral",
            vmin=0, vmax=5, alpha=0.65, origin="lower"
        )
        axes[0, 2].set_title("nnU-Net Prediction")

        axes[0, 3].axis("off")
        axes[0, 3].text(
            0.05, 0.8,
            "Error map legend\n\n"
            "Green: True Positive\n"
            "Red: False Positive\n"
            "Blue: False Negative",
            fontsize=12,
            va="top"
        )

        for ax, label in zip(axes[1], CLASSES):
            error_overlay(ct, gt_slice, pred_slice, label, ax)

        fig.tight_layout()
        output_path = OUTPUT_DIR / f"{case_id}_comparison.png"
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(fig)

        print("Saved:", output_path)

    print("\nCorrected visualizations completed.")
    print("Output directory:", OUTPUT_DIR)

if __name__ == "__main__":
    main()
