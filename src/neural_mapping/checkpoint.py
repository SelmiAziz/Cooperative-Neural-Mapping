from pathlib import Path
import torch


def save_checkpoint(
    net,
    optim,
    epoch,
    hist,
    path,
    occupancy_grid=None,
    sampling_mode="uniform",
):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": net.state_dict(),
        "optimizer_state_dict": optim.state_dict(),
        "history": hist,
        "sampling_mode": sampling_mode
    }

    if occupancy_grid is not None:

        checkpoint["occupancy_state_dict"] = (
            occupancy_grid.state_dict()
        )

    torch.save(checkpoint, path)


def load_checkpoint(
    net,
    optim,
    path,
    device="cuda",
    occupancy_grid=None,
    sampling_mode="uniform",
):

    checkpoint = torch.load(
        path,
        map_location=device
    )

    saved_mode = checkpoint.get("sampling_mode", "uniform")

    if saved_mode != sampling_mode:
        raise ValueError("Checkpoint sampling mode mismatch")

    net.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optim.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    if occupancy_grid is not None:

        if "occupancy_state_dict" not in checkpoint:
            raise ValueError("Missing occupancy grid state")

        occupancy_grid.load_state_dict(
            checkpoint["occupancy_state_dict"]
        )

    start_epoch = checkpoint["epoch"] + 1

    hist = checkpoint["history"]

    return start_epoch, hist
