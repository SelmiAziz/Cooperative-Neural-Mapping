from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def plot_training_loss(hist, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    epochs = [item["epoch"] + 1 for item in hist]
    losses = [item["train_loss"] for item in hist]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, losses, marker="o")

    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Centralized Training Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "training_loss.png",
        dpi=150
    )

    plt.close()


def save_render_comparisons(renders, output_dir):
    output_dir = Path(output_dir) / "renders"
    output_dir.mkdir(parents=True, exist_ok=True)

    for item in renders:
        frame = item["frame"]

        target = item["ground_truth"].numpy()
        pred = item["prediction"].numpy()

        error = np.mean(
            np.abs(target - pred),
            axis=-1
        )

        plt.imsave(
            output_dir / f"ground_truth_{frame:04d}.png",
            target
        )

        plt.imsave(
            output_dir / f"predicted_{frame:04d}.png",
            pred
        )

        fig, axes = plt.subplots(
            1, 3, figsize=(15, 5)
        )

        axes[0].imshow(target)
        axes[0].set_title("Ground Truth")

        axes[1].imshow(pred)
        axes[1].set_title("Prediction")

        error_plot = axes[2].imshow(
            error,
            cmap="inferno",
            vmin=0,
            vmax=1
        )

        axes[2].set_title("Absolute RGB Error")

        for ax in axes:
            ax.axis("off")

        fig.colorbar(
            error_plot,
            ax=axes[2],
            fraction=0.046
        )

        fig.tight_layout()

        fig.savefig(
            output_dir / f"comparison_{frame:04d}.png",
            dpi=150
        )

        plt.close(fig)


def plot_evaluation_metrics(results, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = [item["frame"] for item in results]

    for metric in ["psnr", "ssim", "lpips"]:
        values = [item[metric] for item in results]

        plt.figure(figsize=(8, 5))

        plt.bar(
            [str(frame) for frame in frames],
            values
        )

        plt.xlabel("Evaluation Frame")
        plt.ylabel(metric.upper())
        plt.title(f"{metric.upper()} per Frame")
        plt.tight_layout()

        plt.savefig(
            output_dir / f"{metric}.png",
            dpi=150
        )

        plt.close()
