from pathlib import Path
from neural_mapping.datasets.download import download_replica
from neural_mapping.datasets.replica import get_cam_params, train_eval_sets
from neural_mapping.training import train
from neural_mapping.models import NGPWithHashEncoding
from torch.utils.data import DataLoader
import torch
import random
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SCENE = "office0"
SEED = 2137
EPOCHS = 5
DEVICE = 'cuda'


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print("=== Cooperative Neural Mapping ===")

    print("\n[1] Dataset preparation")
    ds_path = download_replica(DATA_DIR)
    ds_train, ds_eval, scene_norm = train_eval_sets(ds_path / SCENE)
    dl_train = DataLoader(ds_train, 1, shuffle=True)
    dl_eval = DataLoader(ds_eval, 1)
    net = NGPWithHashEncoding().to(DEVICE)
    train(net, dl_train, EPOCHS, get_cam_params(ds_path), device=DEVICE)

    print(f"Dataset: {ds_path}")
    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
