"""Round-based distributed cooperative training loop (C-ADMM / DiNNO style)."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import trange

from neural_mapping.checkpoint import save_checkpoint
from neural_mapping.consensus import ConsensusCoordinator
from neural_mapping.datasets.occupancy_sampling import occupancy_ray_marching
from neural_mapping.datasets.sampling import (
    ray_marching,
    sample_image_at_rays,
    sample_rays,
)


def _infinite_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def train_cooperative(
    models: List[nn.Module],
    train_loaders: List[DataLoader],
    epochs: int,
    cam_config: dict,
    coordinator: ConsensusCoordinator,
    lr: float = 0.001,
    seed: int = 2137,
    device: str = "cuda",
    checkpoint_dirs: Optional[List[Path]] = None,
    sampling_mode: str = "occupancy",
    occupancy_grids: Optional[List] = None,
    rays_per_iteration: int = 1000,
    sync_every: int = 100,
    shared_init: bool = True,
) -> Tuple[List[List[dict]], List[dict]]:
    """Train N robot models cooperatively via C-ADMM communication rounds.

    Follows DiNNO Algorithm 1 ordering for C-ADMM / penalty modes:
        communicate theta^r -> update dual p^{r+1} & midpoint m^r
        -> run B local optimizer steps for theta^{r+1}.

    When `shared_init=True`, round 0 starts immediately with identical weights
    and zero dual variables (no redundant init communication).

    Returns:
        per_robot_hist: List of per-epoch metric dicts for each robot.
        consensus_hist: List of per-round consensus and communication stats.
    """
    num_robots = len(models)
    if len(train_loaders) != num_robots:
        raise ValueError("train_loaders length must match models length")
    if sampling_mode not in ("uniform", "occupancy"):
        raise ValueError("Invalid sampling mode")
    if sampling_mode == "occupancy" and (
        occupancy_grids is None or len(occupancy_grids) != num_robots
    ):
        raise ValueError("occupancy_grids must be provided for every robot")
    if sync_every < 1:
        raise ValueError("sync_every must be >= 1")

    random.seed(seed)

    optimizers = [
        torch.optim.Adam(params=m.parameters(), lr=lr) for m in models
    ]
    for m in models:
        m.train()

    steps_per_epoch = [len(dl) for dl in train_loaders]
    total_steps = [epochs * n for n in steps_per_epoch]
    max_steps = max(total_steps)
    num_rounds = math.ceil(max_steps / sync_every)

    iterators = [_infinite_loader(dl) for dl in train_loaders]
    global_steps = [0] * num_robots

    # Epoch accumulators per robot
    epoch_mse = [0.0] * num_robots
    epoch_cons = [0.0] * num_robots
    epoch_total = [0.0] * num_robots
    epoch_samples = [0] * num_robots
    epoch_rays = [0] * num_robots
    completed_epochs = [0] * num_robots

    per_robot_hist: List[List[dict]] = [[] for _ in range(num_robots)]
    consensus_hist: List[dict] = []

    if not shared_init:
        coordinator.synchronize(models, count_comm=True)

    for r in (pbar := trange(num_rounds, desc="Cooperative rounds")):
        # DiNNO / C-ADMM ordering: sync & dual update before primal steps (r > 0)
        if r > 0 and coordinator.mode != "fedavg":
            coordinator.synchronize(models, count_comm=True)

        round_mse = []
        round_cons = []

        for i in range(num_robots):
            if global_steps[i] >= total_steps[i]:
                continue

            steps_this_round = min(sync_every, total_steps[i] - global_steps[i])
            net = models[i]
            optim = optimizers[i]
            occ_grid = occupancy_grids[i] if sampling_mode == "occupancy" else None

            for _ in range(steps_this_round):
                cam_pose, target_image = next(iterators[i])
                cam_pose = cam_pose[0].to(device)
                target_image = target_image[0]

                optim.zero_grad()

                rays, indexes = sample_rays(
                    cam_pose,
                    cam_config,
                    rays_per_iteration,
                )

                if sampling_mode == "uniform":
                    colors = ray_marching(net, cam_pose[:3, -1], rays)
                    num_samples = len(rays) * 1024
                else:
                    occ_grid.update(net, global_steps[i])
                    colors, stats = occupancy_ray_marching(
                        net,
                        cam_pose[:3, -1],
                        rays,
                        occ_grid,
                        return_stats=True,
                    )
                    num_samples = stats["num_samples"]

                colors_true = (
                    sample_image_at_rays(target_image, indexes)
                    .to(device)
                    .float()
                    / 255.0
                )

                mse_loss = nn.functional.mse_loss(
                    colors.flatten(),
                    colors_true.flatten(),
                )
                cons_loss = coordinator.compute_consensus_loss(i, net)
                total_loss = mse_loss + cons_loss

                total_loss.backward()
                optim.step()

                mse_val = float(mse_loss.item())
                cons_val = float(cons_loss.item())
                tot_val = float(total_loss.item())

                epoch_mse[i] += mse_val
                epoch_cons[i] += cons_val
                epoch_total[i] += tot_val
                epoch_samples[i] += num_samples
                epoch_rays[i] += len(rays)
                round_mse.append(mse_val)
                round_cons.append(cons_val)

                global_steps[i] += 1

                # Check epoch boundary for robot i
                if global_steps[i] % steps_per_epoch[i] == 0:
                    ep_idx = completed_epochs[i]
                    n_batches = steps_per_epoch[i]
                    avg_samples_per_ray = (
                        epoch_samples[i] / epoch_rays[i]
                        if epoch_rays[i] > 0
                        else 0.0
                    )
                    reduction_percent = (1.0 - avg_samples_per_ray / 1024.0) * 100.0
                    record = {
                        "epoch": ep_idx,
                        "train_loss": epoch_mse[i] / n_batches,
                        "loss": epoch_mse[i] / n_batches,
                        "mse_loss": epoch_mse[i] / n_batches,
                        "consensus_loss": epoch_cons[i] / n_batches,
                        "total_loss": epoch_total[i] / n_batches,
                        "total_samples": epoch_samples[i],
                        "total_rays": epoch_rays[i],
                        "samples_per_ray": avg_samples_per_ray,
                        "avg_samples_per_ray": avg_samples_per_ray,
                        "sample_reduction_percent": reduction_percent,
                    }
                    if sampling_mode == "occupancy" and occ_grid is not None:
                        record["occupancy_ratio"] = occ_grid.occupancy_ratio()

                    per_robot_hist[i].append(record)
                    completed_epochs[i] += 1

                    epoch_mse[i] = 0.0
                    epoch_cons[i] = 0.0
                    epoch_total[i] = 0.0
                    epoch_samples[i] = 0
                    epoch_rays[i] = 0

                    if checkpoint_dirs is not None:
                        ckpt_path = checkpoint_dirs[i] / "last.pt"
                        save_checkpoint(
                            net,
                            optim,
                            ep_idx,
                            per_robot_hist[i],
                            ckpt_path,
                            occupancy_grid=occ_grid,
                            sampling_mode=sampling_mode,
                        )

        # For FedAvg, average neighbor weights after each round's local steps
        if coordinator.mode == "fedavg":
            sync_stats = coordinator.synchronize(models, count_comm=True)
            round_stats = {
                "round": r + 1,
                "rounds_synced": coordinator.rounds_completed,
                "cumulative_comm_bytes": sync_stats["cumulative_comm_bytes"],
                "cumulative_messages": sync_stats["cumulative_messages"],
                "cumulative_broadcast_bytes": sync_stats["cumulative_broadcast_bytes"],
                "consensus_error_l2": sync_stats["consensus_error_l2"],
                "max_pairwise_l2": sync_stats["max_pairwise_l2"],
                "dual_norm_mean": sync_stats["dual_norm_mean"],
            }
        else:
            round_stats = {
                "round": r + 1,
                "rounds_synced": coordinator.rounds_completed,
                "cumulative_comm_bytes": coordinator.total_comm_bytes,
                "cumulative_messages": coordinator.total_messages_sent,
                "cumulative_broadcast_bytes": coordinator.total_broadcast_bytes,
                "consensus_error_l2": coordinator.compute_consensus_error(models),
                "max_pairwise_l2": coordinator.compute_max_pairwise_error(models),
                "dual_norm_mean": coordinator.compute_dual_norm_mean(),
            }

        round_stats["mean_mse_loss"] = (
            sum(round_mse) / len(round_mse) if round_mse else 0.0
        )
        round_stats["mean_cons_loss"] = (
            sum(round_cons) / len(round_cons) if round_cons else 0.0
        )
        consensus_hist.append(round_stats)

        pbar.set_postfix(
            mse=f"{round_stats['mean_mse_loss']:.4f}",
            cons_l2=f"{round_stats['consensus_error_l2']:.3f}",
            comm_mb=f"{round_stats['cumulative_comm_bytes'] / (1024**2):.2f}",
        )

    return per_robot_hist, consensus_hist
