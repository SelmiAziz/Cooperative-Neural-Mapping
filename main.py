from pathlib import Path

from neural_mapping.datasets.download import download_replica
from neural_mapping.datasets.replica import get_cam_params, train_eval_sets
from neural_mapping.datasets.occupancy_sampling import OccupancyGrid

from neural_mapping.training import train
from neural_mapping.models import NGPWithHashEncoding
from neural_mapping.evaluation import evaluate

from neural_mapping.visualization import (
    plot_training_loss,
    save_render_comparisons,
    plot_evaluation_metrics
)

from neural_mapping.metrics import (
    start_measurement,
    stop_measurement,
    measure_model,
    save_metrics,
    save_frame_metrics
)

from torch.utils.data import DataLoader

import torch
import random
import numpy as np
import json


ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"

SCENE = "office0"
SEED = 2137
EPOCHS = 5
DEVICE = "cuda"
RESUME = False

# Dataset configuration
EVAL_FRAC = 0.3
SPLIT_MODE = "uniform_spaced"

# Evaluation configuration
MAX_EVAL_IMAGES = 5
CHUNK_SIZE = 1024

# Training configuration
RAYS_PER_ITERATION = 1000

# Available modes: "uniform", "occupancy"
SAMPLING_MODE = "occupancy"


def main():

    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    if SAMPLING_MODE not in ("uniform", "occupancy"):
        raise ValueError("Invalid sampling mode")

    checkpoint_dir = ROOT / "checkpoints" / SAMPLING_MODE / SPLIT_MODE
    results_dir = ROOT / "results" / SAMPLING_MODE / SPLIT_MODE

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=== Cooperative Neural Mapping ===")
    print(f"Scene: {SCENE}")
    print(f"Sampling mode: {SAMPLING_MODE}")
    print(f"Dataset split: {SPLIT_MODE}")
    print(f"Evaluation fraction: {EVAL_FRAC}")

    # Dataset preparation
    print("\n[1] Dataset preparation")

    ds_path = download_replica(DATA_DIR)

    ds_train, ds_eval, scene_norm = train_eval_sets(
        ds_path / SCENE,
        eval_frac=EVAL_FRAC,
        mode=SPLIT_MODE
    )

    cam_config = get_cam_params(ds_path)

    dl_train = DataLoader(
        ds_train,
        batch_size=1,
        shuffle=True
    )

    print(f"Training images: {len(ds_train)}")
    print(f"Evaluation images: {len(ds_eval)}")

    # Model initialization
    print("\n[2] Model initialization")

    net = NGPWithHashEncoding().to(DEVICE)

    model_metrics = measure_model(net)

    occupancy_grid = None
    occupancy_metrics = {}

    if SAMPLING_MODE == "occupancy":

        occupancy_grid = OccupancyGrid().to(DEVICE)

        grid_bytes = sum(
            buffer.numel() * buffer.element_size()
            for buffer in occupancy_grid.buffers()
        )

        occupancy_metrics = {
            "resolution": occupancy_grid.resolution,
            "num_cells": occupancy_grid.resolution ** 3,
            "grid_size_bytes": grid_bytes,
            "grid_size_mib": grid_bytes / (1024 ** 2)
        }

        print(
            f"Occupancy grid: "
            f"{occupancy_grid.resolution}^3"
        )

    # Training
    print("\n[3] Centralized training")

    start = start_measurement(DEVICE)

    hist = train(
        net,
        dl_train,
        EPOCHS,
        cam_config,
        device=DEVICE,
        seed=SEED,
        checkpoint_path=checkpoint_dir / "latest_checkpoint.pt",
        resume=RESUME,
        sampling_mode=SAMPLING_MODE,
        occupancy_grid=occupancy_grid,
        rays_per_iteration=RAYS_PER_ITERATION
    )

    training_metrics = stop_measurement(start, DEVICE)

    # Sampling statistics
    total_samples = sum(
        item.get("total_samples", 0)
        for item in hist
    )

    total_rays = sum(
        item.get("total_rays", 0)
        for item in hist
    )

    uniform_reference = total_rays * 1024

    sampling_metrics = {
        "total_samples": total_samples,
        "total_rays": total_rays,
        "average_samples_per_ray": (
            total_samples / max(total_rays, 1)
        ),
        "uniform_reference_samples": uniform_reference,
        "sample_reduction_percent": (
            100 * (1 - total_samples / max(uniform_reference, 1))
        )
    }

    if occupancy_grid is not None:

        occupancy_metrics["final_occupancy_ratio"] = (
            occupancy_grid.occupancy_ratio()
        )

    # Save model and training history
    print("\n[4] Saving model and training history")

    model_path = checkpoint_dir / "centralized_model.pt"

    torch.save(net.state_dict(), model_path)

    model_metrics["model_file_bytes"] = (
        model_path.stat().st_size
    )

    if occupancy_grid is not None:

        torch.save(
            occupancy_grid.state_dict(),
            checkpoint_dir / "occupancy_grid.pt"
        )

    with open(
        checkpoint_dir / "training_history.json", "w"
    ) as f:

        json.dump(hist, f, indent=4)

    plot_training_loss(hist, results_dir)

    # Evaluation
    print("\n[5] Evaluation")

    start = start_measurement(DEVICE)

    summary, frame_metrics, renders = evaluate(
        net,
        ds_eval,
        cam_config,
        max_images=MAX_EVAL_IMAGES,
        chunk_size=CHUNK_SIZE,
        device=DEVICE,
        sampling_mode=SAMPLING_MODE,
        occupancy_grid=occupancy_grid
    )

    evaluation_metrics = stop_measurement(start, DEVICE)

    # Visualization
    print("\n[6] Visualization")

    save_render_comparisons(renders, results_dir)

    plot_evaluation_metrics(frame_metrics, results_dir)

    # Save experimental metrics
    print("\n[7] Saving metrics")

    metrics = {
        "configuration": {
            "scene": SCENE,
            "split_mode": SPLIT_MODE,
            "eval_fraction": EVAL_FRAC,
            "seed": SEED,
            "epochs": EPOCHS,
            "resume": RESUME,
            "sampling": SAMPLING_MODE,
            "training_images": len(ds_train),
            "available_evaluation_images": len(ds_eval),
            "max_eval_images": MAX_EVAL_IMAGES,
            "rays_per_iteration": RAYS_PER_ITERATION,
            "chunk_size": CHUNK_SIZE,
            "gpu": torch.cuda.get_device_name(0)
        },
        "model": model_metrics,
        "training": training_metrics,
        "sampling": sampling_metrics,
        "occupancy_grid": occupancy_metrics,
        "evaluation": {
            **summary,
            **evaluation_metrics
        }
    }

    save_metrics(metrics, results_dir)

    save_frame_metrics(frame_metrics, results_dir)

    print(json.dumps(metrics, indent=4))

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
