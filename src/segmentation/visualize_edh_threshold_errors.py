
from pathlib import Path
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/imagesTr"
GT_DIR = ROOT / "nnunet/nnUNet_raw/Dataset501_MBHSeg25/labelsTr"
PROB_DIR = ROOT / "results/segmentation/nnunet_fold0_probabilities"
OUTPUT_DIR = ROOT / "results/segmentation/edh_visual_analysis"

CASES = ["case_0043", "case_0068", "case_0034", "case_0055"]
THRESHOLDS = [0.025, 0.05]

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for case_id in CASES:
        image_path = IMAGE_DIR / f"{case_id}_0000.nii.gz"
        gt_path = GT_DIR / f"{case_id}.nii.gz"
        prob_path = PROB_DIR / f"{case_id}.npz"

        image = np.asarray(nib.load(str(image_path)).dataobj)
        gt = np.asarray(nib.load(str(gt_path)).dataobj)

        with np.load(prob_path) as archive:
            edh_prob = archive["probabilities"][1]

        # CT and GT are (x,y,z); probabilities are (z,y,x).
        if edh_prob.shape != gt.transpose(2, 1, 0).shape:
            raise ValueError(f"Shape mismatch in {case_id}")

        gt_edh = gt == 1

        pred_0025 = edh_prob >= THRESHOLDS[0]
        pred_0050 = edh_prob >= THRESHOLDS[1]

        # Select the slice with the largest EDH reference area.
        # For EDH-negative cases, select the slice with the
        # largest predicted EDH area at threshold 0.025.
        if np.any(gt_edh):
            slice_index = int(np.argmax(gt_edh.sum(axis=(0, 1))))
        else:
            slice_index = int(np.argmax(pred_0025.sum(axis=(1, 2))))

        ct_slice = image[:, :, slice_index].T
        gt_slice = gt_edh[:, :, slice_index].T
        prob_slice = edh_prob[slice_index]

        pred_a = pred_0025[slice_index]
        pred_b = pred_0050[slice_index]

        # Display CT with a fixed brain window.
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))

        axes[0, 0].imshow(ct_slice, cmap="gray", vmin=-20, vmax=80)
        axes[0, 0].set_title(f"Original CT | Slice {slice_index}")

        axes[0, 1].imshow(ct_slice, cmap="gray", vmin=-20, vmax=80)
        axes[0, 1].imshow(gt_slice, cmap="Greens", alpha=0.55)
        axes[0, 1].set_title("Ground-truth EDH")

        axes[0, 2].imshow(ct_slice, cmap="gray", vmin=-20, vmax=80)
        axes[0, 2].imshow(pred_a, cmap="Reds", alpha=0.55)
        axes[0, 2].set_title("EDH prediction | Threshold 0.025")

        axes[1, 0].imshow(ct_slice, cmap="gray", vmin=-20, vmax=80)
        axes[1, 0].imshow(pred_b, cmap="Reds", alpha=0.55)
        axes[1, 0].set_title("EDH prediction | Threshold 0.05")

        fp = pred_a & ~gt_slice
        fn = gt_slice & ~pred_a

        # Error map: green = TP, red = FP, blue = FN.
        error_map = np.zeros((*gt_slice.shape, 3), dtype=float)
        error_map[gt_slice & pred_a] = [0, 1, 0]
        error_map[fp] = [1, 0, 0]
        error_map[fn] = [0, 0, 1]

        axes[1, 1].imshow(ct_slice, cmap="gray", vmin=-20, vmax=80)
        axes[1, 1].imshow(error_map, alpha=0.75)
        axes[1, 1].set_title("Error map at threshold 0.025")

        im = axes[1, 2].imshow(
            prob_slice, cmap="viridis", vmin=0, vmax=0.20
        )
        axes[1, 2].set_title("EDH probability map")
        fig.colorbar(im, ax=axes[1, 2], fraction=0.046, pad=0.04)

        for ax in axes.flat:
            ax.axis("off")

        fig.suptitle(
            f"{case_id} | EDH visual error analysis",
            fontsize=15
        )
        fig.tight_layout()

        output_path = OUTPUT_DIR / f"{case_id}_edh_comparison.png"
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(fig)

        print(f"Saved: {output_path}")

    print("\nEDH visual analysis completed.")

if __name__ == "__main__":
    main()
