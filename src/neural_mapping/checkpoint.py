from pathlib import Path
import torch


def save_checkpoint(net, optim, epoch, hist, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": net.state_dict(),
        "optimizer_state_dict": optim.state_dict(),
        "history": hist
    }

    torch.save(checkpoint, path)


def load_checkpoint(net, optim, path, device="cuda"):
    checkpoint = torch.load(path, map_location=device)

    net.load_state_dict(checkpoint["model_state_dict"])
    optim.load_state_dict(checkpoint["optimizer_state_dict"])

    start_epoch = checkpoint["epoch"] + 1
    hist = checkpoint["history"]

    return start_epoch, hist
