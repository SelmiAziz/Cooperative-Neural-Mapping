import argparse
from pathlib import Path

from neural_mapping.datasets.download import download_replica
from neural_mapping.datasets.replica import (
    DEFAULT_EVAL_FRAC,
    DEFAULT_GLOBAL_EVAL_IMAGES,
    DEFAULT_SPLIT_MODE,
    get_cam_params,
    train_eval_sets,
)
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

# Dataset configuration (Dec 30 TA protocol: global 80/20 periodic split)
EVAL_FRAC = DEFAULT_EVAL_FRAC
SPLIT_MODE = DEFAULT_SPLIT_MODE

# Evaluation configuration (shared global eval frames across all methods)
MAX_EVAL_IMAGES = DEFAULT_GLOBAL_EVAL_IMAGES
CHUNK_SIZE = 1024

# Training configuration
RAYS_PER_ITERATION = 1000

# Available modes: "uniform", "occupancy"
SAMPLING_MODE = "occupancy"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Centralized Neural Implicit Mapping Baseline"
    )
    parser.add_argument("--scene", type=str, default=SCENE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", type=str, default=DEVICE)
    parser.add_argument("--resume", action="store_true", default=RESUME)
    parser.add_argument(
        "--sampling-mode",
        type=str,
        default=SAMPLING_MODE,
        choices=("uniform", "occupancy"),
    )
    parser.add_argument("--eval-frac", type=float, default=EVAL_FRAC)
    parser.add_argument(
        "--split-mode",
        type=str,
        default=SPLIT_MODE,
        choices=("periodic", "uniform_spaced", "tail", "uniform"),
    )
    parser.add_argument("--max-eval-images", type=int, default=MAX_EVAL_IMAGES)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--rays-per-iteration", type=int, default=RAYS_PER_ITERATION)
    return parser.parse_args()


def main():
    args = parse_args()

    scene = args.scene
    seed = args.seed
    epochs = args.epochs
    device = args.device
    resume = args.resume
    sampling_mode = args.sampling_mode
    eval_frac = args.eval_frac
    split_mode = args.split_mode
    max_eval_images = args.max_eval_images
    chunk_size = args.chunk_size
    rays_per_iteration = args.rays_per_iteration

    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    if sampling_mode not in ("uniform", "occupancy"):
        raise ValueError("Invalid sampling mode")

    checkpoint_dir = ROOT / "checkpoints" / sampling_mode / split_mode
    results_dir = ROOT / "results" / sampling_mode / split_mode

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=== Cooperative Neural Mapping ===")
    print(f"Scene: {scene}")
    print(f"Sampling mode: {sampling_mode}")
    print(f"Dataset split: {split_mode}")
    print(f"Evaluation fraction: {eval_frac}")

    # Dataset preparation
    print("\n[1] Dataset preparation")

    ds_path = download_replica(DATA_DIR)

    ds_train, ds_eval, scene_norm = train_eval_sets(
        ds_path / scene,
        eval_frac=eval_frac,
        mode=split_mode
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

    net = NGPWithHashEncoding(seed=seed).to(device)

    model_metrics = measure_model(net)

    occupancy_grid = None
    occupancy_metrics = {}

    if sampling_mode == "occupancy":

        occupancy_grid = OccupancyGrid().to(device)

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

    start = start_measurement(device)

    hist = train(
        net,
        dl_train,
        epochs,
        cam_config,
        device=device,
        seed=seed,
        checkpoint_path=checkpoint_dir / "latest_checkpoint.pt",
        resume=resume,
        sampling_mode=sampling_mode,
        occupancy_grid=occupancy_grid,
        rays_per_iteration=rays_per_iteration
    )

    training_metrics = stop_measurement(start, device)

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

    start = start_measurement(device)

    summary, frame_metrics, renders = evaluate(
        net,
        ds_eval,
        cam_config,
        max_images=max_eval_images,
        chunk_size=chunk_size,
        device=device,
        sampling_mode=sampling_mode,
        occupancy_grid=occupancy_grid
    )

    evaluation_metrics = stop_measurement(start, device)

    # Visualization
    print("\n[6] Visualization")

    save_render_comparisons(renders, results_dir)

    plot_evaluation_metrics(frame_metrics, results_dir)

    # Save experimental metrics
    print("\n[7] Saving metrics")

    gpu_name = (
        torch.cuda.get_device_name(0)
        if torch.device(device).type == "cuda" and torch.cuda.is_available()
        else device
    )

    metrics = {
        "configuration": {
            "scene": scene,
            "split_mode": split_mode,
            "eval_fraction": eval_frac,
            "seed": seed,
            "epochs": epochs,
            "resume": resume,
            "sampling": sampling_mode,
            "training_images": len(ds_train),
            "available_evaluation_images": len(ds_eval),
            "max_eval_images": max_eval_images,
            "rays_per_iteration": rays_per_iteration,
            "chunk_size": chunk_size,
            "gpu": gpu_name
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
