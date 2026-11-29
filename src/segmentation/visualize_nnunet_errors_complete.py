
from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/imagesTr"
GT_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/labelsTr"
PRED_DIR = ROOT / "results/segmentation/nnunet_fold0_validation"
OUTPUT_DIR = ROOT / "results/segmentation/nnunet_error_visualizations_complete"

CASES = ["case_0005", "case_0034", "case_0068"]

CLASSES = {
    1: "Epidural",
    2: "Intraparenchymal",
    3: "Intraventricular",
    4: "Subarachnoid",
    5: "Subdural",
}

# Error map: 0 = background, 1 = TP, 2 = FP, 3 = FN
ERROR_COLORS = ["black", "lime", "red", "blue"]
ERROR_CMAP = ListedColormap(ERROR_COLORS)


def load_volume(path):
    nii = nib.load(str(path))
    return nii.get_fdata(), nii.affine, nii.header.get_zooms()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for case in CASES:
        image_path = IMAGE_DIR / f"{case}_0000.nii.gz"
        gt_path = GT_DIR / f"{case}.nii.gz"
        pred_path = PRED_DIR / f"{case}.nii.gz"

        for path in [image_path, gt_path, pred_path]:
            if not path.exists():
                raise FileNotFoundError(f"Missing file: {path}")

        image, _, _ = load_volume(image_path)
        gt, _, _ = load_volume(gt_path)
        pred, _, _ = load_volume(pred_path)

        if image.shape != gt.shape or gt.shape != pred.shape:
            raise ValueError(
                f"{case}: shape mismatch: "
                f"image={image.shape}, GT={gt.shape}, prediction={pred.shape}"
            )

        gt = np.rint(gt).astype(np.uint8)
        pred = np.rint(pred).astype(np.uint8)

        # Select the axial slice containing the greatest total
        # number of ground-truth and predicted hemorrhage voxels.
        slice_scores = np.count_nonzero(gt, axis=(0, 1))
        slice_scores += np.count_nonzero(pred, axis=(0, 1))
        slice_index = int(np.argmax(slice_scores))

        ct_slice = image[:, :, slice_index].T
        gt_slice = gt[:, :, slice_index].T
        pred_slice = pred[:, :, slice_index].T

        fig, axes = plt.subplots(3, 3, figsize=(17, 15))
        fig.suptitle(
            f"{case} — nnU-Net Five-Class Error Analysis "
            f"(Axial Slice {slice_index})",
            fontsize=16,
            fontweight="bold",
        )

        # Panel 1: Original CT
        axes[0, 0].imshow(ct_slice, cmap="gray", vmin=0, vmax=80)
        axes[0, 0].set_title("Original CT")

        # Panel 2: Ground truth
        axes[0, 1].imshow(ct_slice, cmap="gray", vmin=0, vmax=80)
        axes[0, 1].imshow(
            np.ma.masked_where(gt_slice == 0, gt_slice),
            cmap="tab10", vmin=1, vmax=5, alpha=0.65
        )
        axes[0, 1].set_title("Ground Truth")

        # Panel 3: Prediction
        axes[0, 2].imshow(ct_slice, cmap="gray", vmin=0, vmax=80)
        axes[0, 2].imshow(
            np.ma.masked_where(pred_slice == 0, pred_slice),
            cmap="tab10", vmin=1, vmax=5, alpha=0.65
        )
        axes[0, 2].set_title("nnU-Net Prediction")

        # Panels 4–8: All five subtype error maps
        positions = [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1)]

        for (label, class_name), (row, col) in zip(
            CLASSES.items(), positions
        ):
            gt_mask = gt_slice == label
            pred_mask = pred_slice == label

            error_map = np.zeros(gt_slice.shape, dtype=np.uint8)
            error_map[gt_mask & pred_mask] = 1  # True positive
            error_map[~gt_mask & pred_mask] = 2  # False positive
            error_map[gt_mask & ~pred_mask] = 3  # False negative

            axes[row, col].imshow(error_map, cmap=ERROR_CMAP, vmin=0, vmax=3)
            axes[row, col].set_title(f"{class_name} — Error Map")

        # Panel 9: Legend
        axes[2, 2].axis("off")
        legend_text = (
            "ERROR MAP LEGEND\n\n"
            "Green  = True Positive (TP)\n"
            "Red    = False Positive (FP)\n"
            "Blue   = False Negative (FN)\n"
            "Black  = Background\n\n"
            f"Selected axial slice: {slice_index}\n"
            f"Volume dimensions: {image.shape}"
        )
        axes[2, 2].text(
            0.05, 0.8, legend_text,
            fontsize=12, va="top", family="monospace"
        )

        for ax in axes.flat:
            if ax.has_data():
                ax.axis("off")

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        output_path = OUTPUT_DIR / f"{case}_complete_comparison.png"
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(fig)

        print(f"Saved: {output_path}")

    print("\nFive-class visualization completed.")


if __name__ == "__main__":
    main()
