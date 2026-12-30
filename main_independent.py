import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from neural_mapping.datasets.download import download_replica
from neural_mapping.datasets.occupancy_sampling import OccupancyGrid
from neural_mapping.datasets.partition import (
    DEFAULT_BOUNDARY_K,
    SUPPORTED_NUM_ROBOTS,
    partition_replica_dataset,
)
from neural_mapping.datasets.replica import (
    DEFAULT_EVAL_FRAC,
    DEFAULT_GLOBAL_EVAL_IMAGES,
    DEFAULT_SPLIT_MODE,
    get_cam_params,
)
from neural_mapping.evaluation_independent import (
    evaluate_independent,
    plot_multi_robot_training_loss,
    save_independent_evaluation,
)
from neural_mapping.metrics import (
    measure_model,
    save_frame_metrics,
    save_metrics,
    start_measurement,
    stop_measurement,
)
from neural_mapping.models import NGPWithHashEncoding
from neural_mapping.training import train
from neural_mapping.visualization import (
    plot_evaluation_metrics,
    plot_training_loss,
)


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

NUM_ROBOTS = 4
SCENE = "office0"
SEED = 2137
EPOCHS = 5
DEVICE = "cuda"
RESUME = False

EVAL_FRAC = DEFAULT_EVAL_FRAC
SPLIT_MODE = DEFAULT_SPLIT_MODE
BOUNDARY_K = DEFAULT_BOUNDARY_K
MAX_EVAL_IMAGES = DEFAULT_GLOBAL_EVAL_IMAGES
CHUNK_SIZE = 1024
RAYS_PER_ITERATION = 1000

# Available modes: "uniform", "occupancy"
SAMPLING_MODE = "occupancy"


def _compute_sampling_metrics(hist: list[dict]) -> dict:
    """Aggregate ray and sample counts from a robot's training history."""
    total_samples = sum(item.get("total_samples", 0) for item in hist)
    total_rays = sum(item.get("total_rays", 0) for item in hist)
    uniform_reference = total_rays * 1024

    return {
        "total_samples": total_samples,
        "total_rays": total_rays,
        "average_samples_per_ray": total_samples / max(total_rays, 1),
        "uniform_reference_samples": uniform_reference,
        "sample_reduction_percent": (
            100.0 * (1.0 - total_samples / max(uniform_reference, 1))
        ),
    }


def _occupancy_metrics(occupancy_grid: OccupancyGrid) -> dict:
    """Measure static buffer footprint of an occupancy grid."""
    grid_bytes = sum(
        buf.numel() * buf.element_size() for buf in occupancy_grid.buffers()
    )
    return {
        "resolution": occupancy_grid.resolution,
        "num_cells": occupancy_grid.resolution ** 3,
        "grid_size_bytes": grid_bytes,
        "grid_size_mib": grid_bytes / (1024 ** 2),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Independent Multi-Robot Neural Implicit Mapping"
    )
    parser.add_argument(
        "--num-robots",
        type=int,
        default=NUM_ROBOTS,
        choices=SUPPORTED_NUM_ROBOTS,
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
    parser.add_argument("--boundary-k", type=int, default=BOUNDARY_K)
    parser.add_argument("--max-eval-images", type=int, default=MAX_EVAL_IMAGES)
    return parser.parse_args()


def main():
    args = parse_args()
    num_robots = args.num_robots
    scene = args.scene
    epochs = args.epochs
    seed = args.seed
    device = args.device
    resume = args.resume
    sampling_mode = args.sampling_mode
    eval_frac = args.eval_frac
    split_mode = args.split_mode
    boundary_k = args.boundary_k
    max_eval_images = args.max_eval_images

    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    checkpoint_root = (
        ROOT / "checkpoints" / "independent" / sampling_mode / split_mode / f"n{num_robots}"
    )
    results_root = (
        ROOT / "results" / "independent" / sampling_mode / split_mode / f"n{num_robots}"
    )
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    results_root.mkdir(parents=True, exist_ok=True)

    print("=== Independent Multi-Robot Neural Mapping ===")
    print(
        f"Robots: {num_robots} | Scene: {scene} | Sampling: {sampling_mode} | "
        f"Split: {split_mode} ({eval_frac:.2f}) | Boundary K: {boundary_k}"
    )

    # [1] Dataset preparation and global-first partitioning
    print("\n[1] Dataset preparation and partitioning")
    ds_path = download_replica(DATA_DIR)
    cam_config = get_cam_params(ds_path)

    partitioned = partition_replica_dataset(
        scene_path=ds_path / scene,
        num_robots=num_robots,
        eval_frac=eval_frac,
        split_mode=split_mode,
        boundary_k=boundary_k,
    )

    print(
        f"Total frames: {partitioned.total_frames} | "
        f"Global train: {len(partitioned.global_train_indices)} | "
        f"Global eval: {len(partitioned.global_eval_indices)}"
    )
    print(
        f"Boundaries: {len(partitioned.boundaries)} "
        f"(K={partitioned.boundary_k} before + K={partitioned.boundary_k} after each)"
    )
    for robot in partitioned.robots:
        print(
            f"  Robot {robot.robot_id}: "
            f"frames [{robot.segment_start}..{robot.segment_end}] | "
            f"train={len(robot.train_dataset)} | eval={len(robot.eval_dataset)}"
        )

    # [2] Sequential independent training
    print("\n[2] Sequential independent training")
    models = []
    occupancy_grids = []
    histories = []
    robot_reports = {}

    for robot in partitioned.robots:
        rid = robot.robot_id
        print(f"\n--- Training Robot {rid} / {num_robots - 1} ---")

        robot_ckpt_dir = checkpoint_root / f"robot_{rid}"
        robot_res_dir = results_root / f"robot_{rid}"
        robot_ckpt_dir.mkdir(parents=True, exist_ok=True)
        robot_res_dir.mkdir(parents=True, exist_ok=True)

        dl_train = DataLoader(
            robot.train_dataset,
            batch_size=1,
            shuffle=True,
        )

        net = NGPWithHashEncoding(seed=seed).to(device)
        model_metrics = measure_model(net)

        occ_grid = None
        occ_metrics = {}
        if sampling_mode == "occupancy":
            occ_grid = OccupancyGrid().to(device)
            occ_metrics = _occupancy_metrics(occ_grid)

        start = start_measurement(device)
        hist = train(
            net,
            dl_train,
            epochs,
            cam_config,
            device=device,
            seed=seed,
            checkpoint_path=robot_ckpt_dir / "latest_checkpoint.pt",
            resume=resume,
            sampling_mode=sampling_mode,
            occupancy_grid=occ_grid,
            rays_per_iteration=RAYS_PER_ITERATION,
        )
        training_metrics = stop_measurement(start, device)

        sampling_metrics = _compute_sampling_metrics(hist)
        if occ_grid is not None:
            occ_metrics["final_occupancy_ratio"] = occ_grid.occupancy_ratio()

        model_path = robot_ckpt_dir / "model.pt"
        torch.save(net.state_dict(), model_path)
        model_metrics["model_file_bytes"] = model_path.stat().st_size

        if occ_grid is not None:
            torch.save(
                occ_grid.state_dict(),
                robot_ckpt_dir / "occupancy_grid.pt",
            )

        with open(robot_ckpt_dir / "training_history.json", "w") as f:
            json.dump(hist, f, indent=4)

        plot_training_loss(hist, robot_res_dir)

        robot_report = {
            "robot_id": rid,
            "segment_range": [robot.segment_start, robot.segment_end],
            "training_images": len(robot.train_dataset),
            "evaluation_images": len(robot.eval_dataset),
            "model": model_metrics,
            "training": training_metrics,
            "sampling": sampling_metrics,
            "occupancy_grid": occ_metrics,
            "final_train_loss": hist[-1]["train_loss"] if hist else None,
        }
        save_metrics(robot_report, robot_res_dir)

        models.append(net)
        occupancy_grids.append(occ_grid)
        histories.append(hist)
        robot_reports[f"robot_{rid}"] = robot_report

    plot_multi_robot_training_loss(
        histories,
        results_root,
        title=f"Independent Training Loss ({num_robots} Robots)",
    )

    # [3] Cross-robot, per-robot, symmetric boundary, and oracle global evaluation
    print("\n[3] Cross-robot, boundary, and oracle global evaluation")
    eval_start = start_measurement(device)
    eval_output = evaluate_independent(
        models=models,
        occupancy_grids=occupancy_grids,
        partitioned=partitioned,
        cam_config=cam_config,
        max_global_eval_images=max_eval_images,
        chunk_size=CHUNK_SIZE,
        device=device,
        sampling_mode=sampling_mode,
    )
    eval_runtime = stop_measurement(eval_start, device)

    # [4] Save evaluation results and visualizations
    print("\n[4] Saving evaluation results and visualizations")
    save_independent_evaluation(eval_output, results_root)

    for rid in range(num_robots):
        own_pair = eval_output["pair_results"][f"model_{rid}_on_robot_{rid}"]
        robot_res_dir = results_root / f"robot_{rid}"
        save_frame_metrics(own_pair["frames"], robot_res_dir)
        plot_evaluation_metrics(own_pair["frames"], robot_res_dir)

    gpu_name = (
        torch.cuda.get_device_name(0)
        if torch.device(device).type == "cuda" and torch.cuda.is_available()
        else device
    )

    experiment_metrics = {
        "configuration": {
            "num_robots": num_robots,
            "scene": scene,
            "seed": seed,
            "epochs": epochs,
            "resume": resume,
            "sampling": sampling_mode,
            "eval_frac": eval_frac,
            "split_mode": split_mode,
            "boundary_k": boundary_k,
            "max_global_eval_images": max_eval_images,
            "rays_per_iteration": RAYS_PER_ITERATION,
            "chunk_size": CHUNK_SIZE,
            "gpu": gpu_name,
        },
        "communication_cost_bytes": 0,
        "robots": robot_reports,
        "evaluation": {
            "matrices": eval_output["matrices"],
            "per_robot": eval_output["per_robot"],
            "aggregate": eval_output["aggregate"],
            "oracle_global": eval_output["oracle_global"],
            "boundary_evaluation": eval_output["boundary_evaluation"],
            "selected_global_eval_frames": eval_output["selected_global_eval_frames"],
            "selected_eval_frames": eval_output["selected_eval_frames"],
            **eval_runtime,
        },
    }

    save_metrics(experiment_metrics, results_root)

    agg = eval_output["aggregate"]
    og = agg["oracle_global"]
    print("\n=== Independent Summary ===")
    print(
        f"Diagonal mean        : PSNR={agg['diagonal_mean']['psnr']:.2f} dB | "
        f"SSIM={agg['diagonal_mean']['ssim']:.4f} | LPIPS={agg['diagonal_mean']['lpips']:.4f}"
    )
    print(
        f"Off-diag mean        : PSNR={agg['off_diagonal_mean']['psnr']:.2f} dB | "
        f"SSIM={agg['off_diagonal_mean']['ssim']:.4f} | LPIPS={agg['off_diagonal_mean']['lpips']:.4f}"
    )
    print(
        f"All-robots global avg: PSNR={agg['all_robots_global_mean']['psnr']:.2f} dB | "
        f"SSIM={agg['all_robots_global_mean']['ssim']:.4f} | LPIPS={agg['all_robots_global_mean']['lpips']:.4f}"
    )
    print(
        f"Oracle global (optimistic upper bound): "
        f"PSNR={og['psnr']:.2f} dB | SSIM={og['ssim']:.4f} | LPIPS={og['lpips']:.4f} "
        f"(boundary frames={og['num_boundary_frames']}/{og['num_images']})"
    )
    if "boundary_mean" in agg:
        bm = agg["boundary_mean"]
        print(
            f"Boundary mean        : PSNR={bm['psnr']:.2f} dB | "
            f"SSIM={bm['ssim']:.4f} | LPIPS={bm['lpips']:.4f}"
        )
    print("\nIndependent multi-robot pipeline completed successfully!")


if __name__ == "__main__":
    main()
