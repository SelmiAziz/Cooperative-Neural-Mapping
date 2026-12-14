from torch import nn
from torch.utils.data import DataLoader
import torch
from tqdm import trange, tqdm
from typing import List
import random
from pathlib import Path

from neural_mapping.datasets.sampling import (
    sample_rays,
    ray_marching,
    sample_image_at_rays
)

from neural_mapping.datasets.occupancy_sampling import (
    occupancy_ray_marching
)

from neural_mapping.checkpoint import (
    save_checkpoint,
    load_checkpoint
)


def train(
    net: nn.Module,
    train_data: DataLoader,
    epochs: int,
    cam_config: dict,
    lr: float = 0.001,
    seed: int = 2137,
    device: str = "cuda",
    checkpoint_path=None,
    resume: bool = False,
    sampling_mode: str = "uniform",
    occupancy_grid=None,
    rays_per_iteration: int = 1000,
) -> List[dict]:

    assert train_data.batch_size == 1

    if sampling_mode not in ("uniform", "occupancy"):
        raise ValueError("Invalid sampling mode")

    if sampling_mode == "occupancy" and occupancy_grid is None:
        raise ValueError("Occupancy grid is required")

    random.seed(seed)

    optim = torch.optim.Adam(
        params=net.parameters(),
        lr=lr
    )

    net.train()

    hist = []
    start_epoch = 0

    # Resume training
    if resume:

        if checkpoint_path is None:
            raise ValueError("Checkpoint path is required")

        if not Path(checkpoint_path).exists():
            raise FileNotFoundError(checkpoint_path)

        start_epoch, hist = load_checkpoint(
            net,
            optim,
            checkpoint_path,
            device,
            occupancy_grid=occupancy_grid,
            sampling_mode=sampling_mode
        )

        print(f"Resuming training from epoch {start_epoch}")

    global_step = start_epoch * len(train_data)

    # Training loop
    for e in (tr := trange(start_epoch, epochs)):

        loss_acc = 0.0
        total_samples = 0
        total_rays = 0

        progress = tqdm(
            train_data,
            desc=f"Epoch {e + 1}"
        )

        for cam_pose, target_image in progress:

            cam_pose = cam_pose[0].to(device)
            target_image = target_image[0]

            optim.zero_grad()

            # Generate camera rays
            rays, indexes = sample_rays(
                cam_pose,
                cam_config,
                rays_per_iteration
            )

            # Select sampling method
            if sampling_mode == "uniform":

                colors = ray_marching(
                    net,
                    cam_pose[:3, -1],
                    rays
                )

                num_samples = len(rays) * 1024

            else:

                # Update occupancy every 16 iterations
                occupancy_grid.update(
                    net,
                    global_step
                )

                colors, stats = occupancy_ray_marching(
                    net,
                    cam_pose[:3, -1],
                    rays,
                    occupancy_grid,
                    return_stats=True
                )

                num_samples = stats["num_samples"]

            # Ground truth pixel colors
            colors_true = sample_image_at_rays(
                target_image,
                indexes
            ).to(device).float() / 255.0

            # Reconstruction loss
            loss = nn.functional.mse_loss(
                colors.flatten(),
                colors_true.flatten()
            )

            # Backpropagation
            loss.backward()

            optim.step()

            # Statistics
            loss_acc += loss.item()

            total_samples += num_samples
            total_rays += len(rays)

            global_step += 1

        # Epoch statistics
        avg_loss = loss_acc / len(train_data)

        epoch_metrics = {
            "epoch": e,
            "train_loss": avg_loss,
            "total_samples": total_samples,
            "total_rays": total_rays,
            "samples_per_ray": (
                total_samples / max(total_rays, 1)
            ),
            "samples_per_iteration": (
                total_samples / len(train_data)
            )
        }

        if sampling_mode == "occupancy":

            epoch_metrics["occupancy_ratio"] = (
                occupancy_grid.occupancy_ratio()
            )

        hist.append(epoch_metrics)

        tr.set_description(
            f"Loss={avg_loss:.6f}"
        )

        print(
            f"\nEpoch {e + 1}/{epochs} | "
            f"Loss: {avg_loss:.6f} | "
            f"Samples/ray: "
            f"{epoch_metrics['samples_per_ray']:.2f}"
        )

        if sampling_mode == "occupancy":

            print(
                f"Occupancy ratio: "
                f"{epoch_metrics['occupancy_ratio']:.2%}"
            )

        # Save checkpoint
        if checkpoint_path is not None:

            save_checkpoint(
                net,
                optim,
                e,
                hist,
                checkpoint_path,
                occupancy_grid=occupancy_grid,
                sampling_mode=sampling_mode
            )

    return hist
