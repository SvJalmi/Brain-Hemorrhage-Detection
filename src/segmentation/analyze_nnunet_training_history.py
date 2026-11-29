
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT = (
    ROOT / "nnunet/nnUNet_results/Dataset501_MBHSeg25/"
    "nnUNetTrainer__nnUNetPlans__2d/fold_0/checkpoint_best.pth"
)

OUTPUT = ROOT / "results/segmentation/nnunet_training_history"
OUTPUT.mkdir(parents=True, exist_ok=True)

def main():
    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False
    )

    log = checkpoint["logging"]

    train_loss = np.asarray(log["train_losses"], dtype=float)
    val_loss = np.asarray(log["val_losses"], dtype=float)
    ema_dice = np.asarray(log["ema_fg_dice"], dtype=float)
    lr = np.asarray(log["lrs"], dtype=float)

    epochs = np.arange(1, len(ema_dice) + 1)

    print("Recorded epochs:", len(ema_dice))
    print("Checkpoint epoch:", checkpoint["current_epoch"])
    print("Best EMA Dice:", checkpoint["_best_ema"])

    print("\nLAST 10 RECORDED EPOCHS")
    print("Epoch | Train loss | Val loss | EMA Dice | Learning rate")

    for i in range(max(0, len(epochs) - 10), len(epochs)):
        print(
            f"{epochs[i]:5d} | "
            f"{train_loss[i]:10.5f} | "
            f"{val_loss[i]:8.5f} | "
            f"{ema_dice[i]:8.5f} | "
            f"{lr[i]:.7f}"
        )

    best_index = int(np.nanargmax(ema_dice))
    print("\nBest recorded EMA Dice epoch:", epochs[best_index])
    print("Best recorded EMA Dice:", ema_dice[best_index])

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    axes[0, 0].plot(epochs, train_loss)
    axes[0, 0].set_title("Training Loss")
    axes[0, 0].set_xlabel("Epoch")

    axes[0, 1].plot(epochs, val_loss)
    axes[0, 1].set_title("Validation Loss")
    axes[0, 1].set_xlabel("Epoch")

    axes[1, 0].plot(epochs, ema_dice)
    axes[1, 0].set_title("EMA Foreground Dice")
    axes[1, 0].set_xlabel("Epoch")

    axes[1, 1].plot(epochs, lr)
    axes[1, 1].set_title("Learning Rate")
    axes[1, 1].set_xlabel("Epoch")

    fig.tight_layout()
    fig.savefig(
        OUTPUT / "nnunet_training_history.png",
        dpi=180
    )
    plt.close(fig)

    print("\nSaved training history plot:")
    print(OUTPUT / "nnunet_training_history.png")

if __name__ == "__main__":
    main()
