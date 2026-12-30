"""Cooperative multi-robot C-ADMM neural mapping entry point (Task 1)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from neural_mapping.consensus import (
    CONSENSUS_MODE_ALIASES,
    SUPPORTED_CONSENSUS_MODES,
    SUPPORTED_TOPOLOGIES,
    TOPOLOGY_ALIASES,
    ConsensusCoordinator,
    build_communication_graph,
    normalize_consensus_mode,
    normalize_topology,
    sync_initial_weights,
)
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

NUM_ROBOTS = 4
TOPOLOGY = "complete"
CONSENSUS_MODE = "cadmm"
RHO = 1e-4
SYNC_EVERY = 100
DUAL_CLIP = 10.0
SHARED_INIT = True

EVAL_FRAC = DEFAULT_EVAL_FRAC
SPLIT_MODE = DEFAULT_SPLIT_MODE
BOUNDARY_K = DEFAULT_BOUNDARY_K
MAX_EVAL_IMAGES = DEFAULT_GLOBAL_EVAL_IMAGES
CHUNK_SIZE = 1024
RAYS_PER_ITERATION = 1000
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


def plot_consensus_convergence(
    consensus_hist: list[dict],
    save_path: Path,
    title: str = "C-ADMM Consensus Convergence",
) -> None:
    if not consensus_hist:
        return

    rounds = [r["round"] for r in consensus_hist]
    errors = [r["consensus_error_l2"] for r in consensus_hist]
    comm_mb = [r["cumulative_comm_bytes"] / (1024 ** 2) for r in consensus_hist]

    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(
        rounds,
        errors,
        color="tab:blue",
        marker="o",
        markersize=3,
        label="Mean Edge L2 Disagreement",
    )
    ax1.set_xlabel("Communication Round")
    ax1.set_ylabel("Parameter L2 Disagreement", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(
        rounds,
        comm_mb,
        color="tab:orange",
        linestyle="--",
        label="Cumulative Comm (MiB)",
    )
    ax2.set_ylabel("Cumulative Communication (MiB)", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    plt.title(title)
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    topology_choices = tuple(
        sorted(set(SUPPORTED_TOPOLOGIES) | set(TOPOLOGY_ALIASES.keys()))
    )
    mode_choices = tuple(
        sorted(set(SUPPORTED_CONSENSUS_MODES) | set(CONSENSUS_MODE_ALIASES.keys()))
    )

    parser = argparse.ArgumentParser(
        description="Cooperative multi-robot C-ADMM neural mapping (Task 1)."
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
    parser.add_argument("--eval-frac", type=float, default=EVAL_FRAC)
    parser.add_argument(
        "--split-mode",
        type=str,
        default=SPLIT_MODE,
        choices=("periodic", "uniform_spaced", "tail", "uniform"),
    )
    parser.add_argument("--boundary-k", type=int, default=BOUNDARY_K)
    parser.add_argument(
        "--topology",
        type=str,
        default=TOPOLOGY,
        choices=topology_choices,
    )
    parser.add_argument(
        "--consensus-mode",
        type=str,
        default=CONSENSUS_MODE,
        choices=mode_choices,
    )
    parser.add_argument("--rho", type=float, default=RHO)
    parser.add_argument("--sync-every", type=int, default=SYNC_EVERY)
    parser.add_argument("--dual-clip", type=float, default=DUAL_CLIP)
    parser.add_argument(
        "--shared-init",
        action=argparse.BooleanOptionalAction,
        default=SHARED_INIT,
        help="Initialize all robots with identical weights before training.",
    )
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", type=str, default=DEVICE)
    parser.add_argument("--max-eval-images", type=int, default=MAX_EVAL_IMAGES)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--rays-per-iteration", type=int, default=RAYS_PER_ITERATION)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    topology = normalize_topology(args.topology)
    consensus_mode = normalize_consensus_mode(args.consensus_mode)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    exp_tag = f"{args.sampling_mode}/{args.split_mode}/{topology}/n{args.num_robots}"
    checkpoint_base = ROOT / "checkpoints" / "cooperative" / exp_tag
    results_base = ROOT / "results" / "cooperative" / exp_tag
    checkpoint_base.mkdir(parents=True, exist_ok=True)
    results_base.mkdir(parents=True, exist_ok=True)

    print("=== Cooperative Neural Mapping (C-ADMM) ===")
    print(
        f"Scene: {args.scene} | Robots: {args.num_robots} | "
        f"Topology: {topology} | Mode: {consensus_mode} | "
        f"rho={args.rho} | sync_every={args.sync_every} | "
        f"shared_init={args.shared_init}"
    )

    # 1. Dataset preparation & global-first partitioning
    print("\n[1] Dataset preparation and partitioning")
    ds_path = download_replica(DATA_DIR)
    cam_config = get_cam_params(ds_path)
    partitioned = partition_replica_dataset(
        scene_path=ds_path / args.scene,
        num_robots=args.num_robots,
        eval_frac=args.eval_frac,
        split_mode=args.split_mode,
        boundary_k=args.boundary_k,
    )

    train_loaders = [
        DataLoader(r.train_dataset, batch_size=1, shuffle=True)
        for r in partitioned.robots
    ]
    print(
        f"Total frames: {partitioned.total_frames} | "
        f"Global train: {len(partitioned.global_train_indices)} | "
        f"Global eval: {len(partitioned.global_eval_indices)} | "
        f"Boundaries: {len(partitioned.boundaries)} (K={partitioned.boundary_k}/side)"
    )
    for r in partitioned.robots:
        print(
            f"  Robot {r.robot_id}: frames [{r.segment_start}..{r.segment_end}] | "
            f"train={len(r.train_dataset)} | eval={len(r.eval_dataset)}"
        )

    # 2. Communication graph & robot models
    print("\n[2] Initializing communication graph and robot models")
    adjacency, edges = build_communication_graph(args.num_robots, topology=topology)
    print(f"Edges ({len(edges)}): {edges}")

    if args.shared_init:
        models = [
            NGPWithHashEncoding(seed=args.seed).to(args.device)
            for _ in range(args.num_robots)
        ]
        sync_initial_weights(models)
    else:
        models = [
            NGPWithHashEncoding(seed=args.seed + i).to(args.device)
            for i in range(args.num_robots)
        ]

    occupancy_grids = (
        [OccupancyGrid().to(args.device) for _ in range(args.num_robots)]
        if args.sampling_mode == "occupancy"
        else None
    )
    occ_metrics_init = [
        _occupancy_metrics(g) for g in occupancy_grids
    ] if occupancy_grids is not None else [{} for _ in range(args.num_robots)]

    coordinator = ConsensusCoordinator(
        models=models,
        adjacency=adjacency,
        edges=edges,
        rho=args.rho,
        mode=consensus_mode,
        dual_clip=args.dual_clip,
    )
    initial_consensus_error = coordinator.compute_consensus_error(models)
    if args.shared_init:
        assert initial_consensus_error == 0.0, (
            f"Shared init must yield 0.0 initial L2 error, got {initial_consensus_error}"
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
    print("\n[3] Cooperative C-ADMM training")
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
        shared_init=args.shared_init,
    )
    train_metrics = stop_measurement(train_start, args.device)

    robot_reports = {}
    for i in range(args.num_robots):
        model_metrics = measure_model(models[i])
        model_path = checkpoint_dirs[i] / "model.pt"
        torch.save(models[i].state_dict(), model_path)
        model_metrics["model_file_bytes"] = model_path.stat().st_size

        occ_metrics = dict(occ_metrics_init[i])
        if occupancy_grids is not None:
            occ_metrics["final_occupancy_ratio"] = occupancy_grids[i].occupancy_ratio()
            torch.save(
                occupancy_grids[i].state_dict(),
                checkpoint_dirs[i] / "occupancy_grid.pt",
            )

        with open(checkpoint_dirs[i] / "training_history.json", "w") as f:
            json.dump(per_robot_hist[i], f, indent=4)

        sampling_metrics = _compute_sampling_metrics(per_robot_hist[i])
        plot_training_loss(per_robot_hist[i], robot_result_dirs[i])

        robot_report = {
            "robot_id": i,
            "segment_range": [
                partitioned.robots[i].segment_start,
                partitioned.robots[i].segment_end,
            ],
            "training_images": len(partitioned.robots[i].train_dataset),
            "evaluation_images": len(partitioned.robots[i].eval_dataset),
            "topology": topology,
            "consensus_mode": consensus_mode,
            "rho": args.rho,
            "model": model_metrics,
            "training": train_metrics,
            "sampling": sampling_metrics,
            "occupancy_grid": occ_metrics,
            "final_train_loss": (
                per_robot_hist[i][-1]["train_loss"] if per_robot_hist[i] else None
            ),
            "history": per_robot_hist[i],
        }
        save_metrics(robot_report, robot_result_dirs[i])
        robot_reports[f"robot_{i}"] = robot_report

    plot_multi_robot_training_loss(
        per_robot_hist,
        results_base,
        title=f"Cooperative C-ADMM Training Loss (N={args.num_robots}, {topology})",
    )
    plot_consensus_convergence(
        consensus_hist,
        results_base / "consensus_convergence.png",
        title=(
            f"C-ADMM Consensus Convergence "
            f"(N={args.num_robots}, {topology}, {consensus_mode})"
        ),
    )

    # 4. Cross-robot, per-robot, symmetric boundary, and oracle global evaluation
    print("\n[4] Cross-robot, boundary, and oracle global evaluation")
    eval_start = start_measurement(args.device)
    eval_summary = evaluate_independent(
        models=models,
        occupancy_grids=occupancy_grids,
        partitioned=partitioned,
        cam_config=cam_config,
        max_global_eval_images=args.max_eval_images,
        chunk_size=args.chunk_size,
        device=args.device,
        sampling_mode=args.sampling_mode,
    )
    eval_runtime = stop_measurement(eval_start, args.device)
    save_independent_evaluation(eval_summary, results_base)

    # 5. Save overall experiment summary
    final_l2 = consensus_hist[-1]["consensus_error_l2"] if consensus_hist else 0.0
    final_max_l2 = consensus_hist[-1]["max_pairwise_l2"] if consensus_hist else 0.0
    final_dual_norm = (
        consensus_hist[-1]["dual_norm_mean"] if consensus_hist else 0.0
    )

    gpu_name = (
        torch.cuda.get_device_name(0)
        if torch.device(args.device).type == "cuda" and torch.cuda.is_available()
        else args.device
    )

    config_dict = {
        **vars(args),
        "topology": topology,
        "consensus_mode": consensus_mode,
        "gpu": gpu_name,
    }

    overall = {
        "configuration": config_dict,
        "graph": {
            "topology": topology,
            "edges": edges,
            "adjacency": {str(k): v for k, v in adjacency.items()},
        },
        "communication": {
            "total_comm_bytes": coordinator.total_comm_bytes,
            "total_comm_mib": coordinator.total_comm_bytes / (1024 ** 2),
            "total_messages_sent": coordinator.total_messages_sent,
            "total_broadcast_bytes": coordinator.total_broadcast_bytes,
            "total_broadcast_mib": coordinator.total_broadcast_bytes / (1024 ** 2),
            "param_bytes_per_model": coordinator.param_bytes_per_model,
            "rounds_completed": coordinator.rounds_completed,
        },
        "consensus": {
            "mode": consensus_mode,
            "rho": args.rho,
            "sync_every": args.sync_every,
            "dual_clip": args.dual_clip,
            "shared_init": args.shared_init,
            "initial_consensus_error_l2": initial_consensus_error,
            "final_consensus_error_l2": final_l2,
            "final_max_pairwise_l2": final_max_l2,
            "final_dual_norm_mean": final_dual_norm,
        },
        "communication_cost_bytes": coordinator.total_comm_bytes,
        "communication_cost_mib": coordinator.total_comm_bytes / (1024 ** 2),
        "rounds_completed": coordinator.rounds_completed,
        "final_consensus_error_l2": final_l2,
        "robots": robot_reports,
        "training": train_metrics,
        "consensus_history": consensus_hist,
        "evaluation": {
            "matrices": eval_summary["matrices"],
            "per_robot": eval_summary["per_robot"],
            "aggregate": eval_summary["aggregate"],
            "oracle_global": eval_summary["oracle_global"],
            "boundary_evaluation": eval_summary["boundary_evaluation"],
            "selected_global_eval_frames": eval_summary["selected_global_eval_frames"],
            "selected_eval_frames": eval_summary["selected_eval_frames"],
            **eval_runtime,
        },
    }
    with open(results_base / "metrics.json", "w") as f:
        json.dump(overall, f, indent=2)

    agg = eval_summary["aggregate"]
    og = agg["oracle_global"]
    print("\n=== Cooperative C-ADMM Summary ===")
    print(
        f"Total communication  : {overall['communication_cost_mib']:.2f} MiB "
        f"({coordinator.total_comm_bytes} bytes, {coordinator.total_messages_sent} msgs, "
        f"{coordinator.rounds_completed} sync rounds)"
    )
    print(
        f"Consensus L2 error   : init={initial_consensus_error:.4f} -> "
        f"final={final_l2:.4f} (max_pair={final_max_l2:.4f}, dual_norm={final_dual_norm:.4f})"
    )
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
        f"PSNR={og['psnr']:.2f} dB | SSIM={og['ssim']:.4f} | LPIPS={og['lpips']:.4f}"
    )
    if "boundary_mean" in agg:
        bm = agg["boundary_mean"]
        print(
            f"Boundary mean        : PSNR={bm['psnr']:.2f} dB | "
            f"SSIM={bm['ssim']:.4f} | LPIPS={bm['lpips']:.4f}"
        )


if __name__ == "__main__":
    main()
