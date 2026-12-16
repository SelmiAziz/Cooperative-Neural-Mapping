"""Cooperative multi-robot neural mapping entry point (Task 3)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from neural_mapping.consensus import (
    SUPPORTED_CONSENSUS_MODES,
    SUPPORTED_TOPOLOGIES,
    ConsensusCoordinator,
    build_communication_graph,
)
from neural_mapping.datasets.download import download_replica
from neural_mapping.datasets.occupancy_sampling import OccupancyGrid
from neural_mapping.datasets.partition import (
    SUPPORTED_NUM_ROBOTS,
    partition_replica_dataset,
)
from neural_mapping.datasets.replica import get_cam_params
from neural_mapping.evaluation_independent import (
    evaluate_independent,
    plot_multi_robot_training_loss,
    save_independent_evaluation,
)
from neural_mapping.metrics import (
    measure_model,
    save_metrics,
    start_measurement,
    stop_measurement,
)
from neural_mapping.models import NGPWithHashEncoding
from neural_mapping.training_cooperative import train_cooperative
from neural_mapping.visualization import plot_training_loss


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

SCENE = "office0"
SEED = 2137
EPOCHS = 5
DEVICE = "cuda"

NUM_ROBOTS = 2
TOPOLOGY = "complete"
CONSENSUS_MODE = "dual"
RHO = 1e-2
SYNC_EVERY = 50

MAX_EVAL_IMAGES = 5
CHUNK_SIZE = 1024
RAYS_PER_ITERATION = 1000
SAMPLING_MODE = "occupancy"
BOUNDARY_WINDOW = 25


def plot_consensus_convergence(
    consensus_hist: list[dict],
    save_path: Path,
    title: str = "Consensus Convergence",
) -> None:
    if not consensus_hist:
        return

    rounds = [r["round"] for r in consensus_hist]
    errors = [r["consensus_error_l2"] for r in consensus_hist]
    comm_mb = [r["cumulative_comm_bytes"] / (1024 ** 2) for r in consensus_hist]

    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(rounds, errors, color="tab:blue", marker="o", markersize=3, label="Mean Edge L2 Disagreement")
    ax1.set_xlabel("Communication Round")
    ax1.set_ylabel("Parameter L2 Disagreement", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(rounds, comm_mb, color="tab:orange", linestyle="--", label="Cumulative Comm (MiB)")
    ax2.set_ylabel("Cumulative Communication (MiB)", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    plt.title(title)
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cooperative multi-robot neural mapping (Task 3)."
    )
    parser.add_argument("--scene", type=str, default=SCENE)
    parser.add_argument(
        "--num-robots",
        type=int,
        default=NUM_ROBOTS,
        choices=SUPPORTED_NUM_ROBOTS,
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument(
        "--sampling-mode",
        type=str,
        default=SAMPLING_MODE,
        choices=("uniform", "occupancy"),
    )
    parser.add_argument(
        "--topology",
        type=str,
        default=TOPOLOGY,
        choices=SUPPORTED_TOPOLOGIES,
    )
    parser.add_argument(
        "--consensus-mode",
        type=str,
        default=CONSENSUS_MODE,
        choices=SUPPORTED_CONSENSUS_MODES,
    )
    parser.add_argument("--rho", type=float, default=RHO)
    parser.add_argument("--sync-every", type=int, default=SYNC_EVERY)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", type=str, default=DEVICE)
    parser.add_argument("--max-eval-images", type=int, default=MAX_EVAL_IMAGES)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--rays-per-iteration", type=int, default=RAYS_PER_ITERATION)
    parser.add_argument("--boundary-window", type=int, default=BOUNDARY_WINDOW)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    exp_tag = f"{args.sampling_mode}/{args.topology}/n{args.num_robots}"
    checkpoint_base = ROOT / "checkpoints" / "cooperative" / exp_tag
    results_base = ROOT / "results" / "cooperative" / exp_tag
    checkpoint_base.mkdir(parents=True, exist_ok=True)
    results_base.mkdir(parents=True, exist_ok=True)

    print("=== Cooperative Neural Mapping (Consensus) ===")
    print(
        f"Scene: {args.scene} | Robots: {args.num_robots} | "
        f"Topology: {args.topology} | Mode: {args.consensus_mode} | "
        f"rho: {args.rho} | sync_every: {args.sync_every} | Epochs: {args.epochs}"
    )

    # 1. Dataset preparation & partitioning (same deterministic split as Task 2)
    print("\n[1] Dataset preparation and partitioning")
    ds_path = download_replica(DATA_DIR)
    cam_config = get_cam_params(ds_path)

    partitioned = partition_replica_dataset(
        scene_path=ds_path / args.scene,
        num_robots=args.num_robots,
        eval_frac=0.05,
        boundary_window=args.boundary_window,
    )

    train_loaders = [
        DataLoader(part.train_dataset, batch_size=1, shuffle=True)
        for part in partitioned.robots
    ]
    for part in partitioned.robots:
        print(
            f"  Robot {part.robot_id}: frames [{part.segment_start}..{part.segment_end}) | "
            f"train={len(part.train_dataset)} | eval={len(part.eval_dataset)}"
        )
    print(f"  Boundary eval frames: {len(partitioned.boundary_indices)}")

    # 2. Build communication graph & initialize per-robot models
    print("\n[2] Graph & model initialization")
    adjacency, edges = build_communication_graph(
        args.num_robots, topology=args.topology
    )
    print(f"  Edges ({len(edges)}): {edges}")

    models = [
        NGPWithHashEncoding(seed=args.seed).to(args.device)
        for _ in range(args.num_robots)
    ]
    occupancy_grids = (
        [OccupancyGrid().to(args.device) for _ in range(args.num_robots)]
        if args.sampling_mode == "occupancy"
        else None
    )

    coordinator = ConsensusCoordinator(
        models=models,
        adjacency=adjacency,
        edges=edges,
        rho=args.rho,
        mode=args.consensus_mode,
    )

    checkpoint_dirs = []
    robot_result_dirs = []
    for i in range(args.num_robots):
        cdir = checkpoint_base / f"robot_{i}"
        rdir = results_base / f"robot_{i}"
        cdir.mkdir(parents=True, exist_ok=True)
        rdir.mkdir(parents=True, exist_ok=True)
        checkpoint_dirs.append(cdir)
        robot_result_dirs.append(rdir)

    # 3. Cooperative training
    print("\n[3] Cooperative consensus training")
    train_start = start_measurement(args.device)
    per_robot_hist, consensus_hist = train_cooperative(
        models=models,
        train_loaders=train_loaders,
        epochs=args.epochs,
        cam_config=cam_config,
        coordinator=coordinator,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        checkpoint_dirs=checkpoint_dirs,
        sampling_mode=args.sampling_mode,
        occupancy_grids=occupancy_grids,
        rays_per_iteration=args.rays_per_iteration,
        sync_every=args.sync_every,
    )
    train_metrics = stop_measurement(train_start, args.device)

    for i in range(args.num_robots):
        model_metrics = measure_model(models[i])
        plot_training_loss(per_robot_hist[i], robot_result_dirs[i])
        save_metrics(
            {
                "robot_id": i,
                "topology": args.topology,
                "consensus_mode": args.consensus_mode,
                "rho": args.rho,
                "model": model_metrics,
                "training": train_metrics,
                "history": per_robot_hist[i],
            },
            robot_result_dirs[i],
        )

    plot_multi_robot_training_loss(per_robot_hist, results_base)
    plot_consensus_convergence(
        consensus_hist,
        results_base / "consensus_convergence.png",
        title=f"Consensus Convergence (N={args.num_robots}, {args.topology}, {args.consensus_mode})",
    )

    # 4. Cross-robot & boundary evaluation
    print("\n[4] Cross-robot & boundary evaluation")
    eval_summary = evaluate_independent(
        models=models,
        occupancy_grids=occupancy_grids,
        partitioned=partitioned,
        cam_config=cam_config,
        max_images_per_robot=args.max_eval_images,
        max_boundary_images=args.max_eval_images,
        chunk_size=args.chunk_size,
        device=args.device,
        sampling_mode=args.sampling_mode,
    )
    save_independent_evaluation(eval_summary, results_base)

    # 5. Save overall experiment summary
    overall = {
        "configuration": vars(args),
        "graph": {
            "topology": args.topology,
            "edges": edges,
            "adjacency": {str(k): v for k, v in adjacency.items()},
        },
        "communication_cost_bytes": coordinator.total_comm_bytes,
        "communication_cost_mib": coordinator.total_comm_bytes / (1024 ** 2),
        "rounds_completed": coordinator.rounds_completed,
        "final_consensus_error_l2": (
            consensus_hist[-1]["consensus_error_l2"] if consensus_hist else 0.0
        ),
        "training": train_metrics,
        "consensus_history": consensus_hist,
        "evaluation": {
            "matrices": eval_summary["matrices"],
            "aggregate": eval_summary["aggregate"],
            "selected_eval_frames": eval_summary["selected_eval_frames"],
            "selected_boundary_frames": eval_summary["selected_boundary_frames"],
        },
    }
    with open(results_base / "metrics.json", "w") as f:
        json.dump(overall, f, indent=2)

    agg = eval_summary["aggregate"]
    print("\n=== Cooperative Summary ===")
    print(f"Total communication: {overall['communication_cost_mib']:.2f} MiB ({coordinator.total_comm_bytes} bytes)")
    print(f"Final consensus L2 error: {overall['final_consensus_error_l2']:.4f}")
    print(
        f"Diagonal mean : PSNR={agg['diagonal_mean']['psnr']:.2f} dB | "
        f"SSIM={agg['diagonal_mean']['ssim']:.4f} | LPIPS={agg['diagonal_mean']['lpips']:.4f}"
    )
    print(
        f"Off-diag mean : PSNR={agg['off_diagonal_mean']['psnr']:.2f} dB | "
        f"SSIM={agg['off_diagonal_mean']['ssim']:.4f} | LPIPS={agg['off_diagonal_mean']['lpips']:.4f}"
    )
    print(
        f"Boundary mean : PSNR={agg['boundary_mean']['psnr']:.2f} dB | "
        f"SSIM={agg['boundary_mean']['ssim']:.4f} | LPIPS={agg['boundary_mean']['lpips']:.4f}"
    )


if __name__ == "__main__":
    main()
