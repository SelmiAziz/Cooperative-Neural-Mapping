from torch import nn
from torch.utils.data import Dataset, DataLoader
import torch
from tqdm import trange, tqdm
from neural_mapping.datasets.sampling import sample_rays, ray_marching, sample_image_at_rays
from typing import List
import random
from pathlib import Path
from neural_mapping.checkpoint import save_checkpoint, load_checkpoint


def train(
    net: nn.Module,
    train_data: DataLoader,
    epochs: int,
    cam_config: dict,
    lr: float = 0.001,
    seed: int = 2137,
    device: str = 'cuda',
    checkpoint_path=None,
    resume: bool = False
    ) -> List[dict]:
    """
    trains net, returns metrics history
    """
    assert train_data.batch_size == 1, "currently training loop supports only 1-sized batches (one camera at a time)"
    random.seed(seed)
    optim = torch.optim.Adam(params=net.parameters(), lr=lr)
    net.train()
    hist = []
    start_epoch = 0

    # Load previous checkpoint
    if resume:
        if checkpoint_path is None:
            raise ValueError("Checkpoint path is required")

        if not Path(checkpoint_path).exists():
            raise FileNotFoundError(checkpoint_path)

        start_epoch, hist = load_checkpoint(net, optim, checkpoint_path, device)
        print(f"Resuming training from epoch {start_epoch}")

    for e in (tr:=trange(start_epoch, epochs)):
        loss_acc = 0.
        for cam_pose, target_image in tqdm(train_data):
            cam_pose = cam_pose[0].to(device)
            target_image = target_image[0]
            optim.zero_grad()
            rays, indexes = sample_rays(cam_pose, cam_config, 1000)
            colors = ray_marching(net, cam_pose[:3, -1], rays)
            colors_true = sample_image_at_rays(target_image, indexes).to(device).float() / 255.
            loss = nn.functional.mse_loss(colors.flatten(), colors_true.flatten())
            loss.backward()
            loss_acc += loss.item()
            optim.step()
        tr.set_description(f"Loss={loss_acc / len(train_data)}")
        hist.append({"epoch": e, "train_loss": loss_acc / len(train_data)})

        # Save checkpoint after each epoch
        if checkpoint_path is not None:
            save_checkpoint(net, optim, e, hist, checkpoint_path)

    return hist
