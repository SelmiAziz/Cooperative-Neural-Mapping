from pathlib import Path
import json
from typing import Tuple, Literal, List
from torch.utils.data import Dataset
import numpy as np
import os
from PIL import Image
import random


CAM_FILENAME = "cam_params.json"
POSES_FILENAME = "traj.txt"
IMAGES_DIR = "results"


def get_cam_params(ds_path: Path):
    with open(ds_path / CAM_FILENAME, "r") as f:
        return json.load(f)


class ReconstructionDataset(Dataset):
    def __init__(self, poses: np.ndarray, image_list: List[str], images_path: Path):
        self.images_all = image_list
        self.images_root = images_path
        self.poses = poses

    def __len__(self):
        return len(self.images_all)

    def __getitem__(self, ix):
        pic = Image.open(self.images_root / self.images_all[ix])
        return self.poses[ix], np.array(pic)


def train_eval_sets(scene_path: Path, eval_frac: float = 0.3, mode: Literal["tail", "uniform"] = "tail") -> Tuple[Dataset, Dataset]:
    """
    produces train and eval datasets from given path.
    eval_frac: proportion of images in eval set
    mode: image sampling mode:
        * "tail": last {eval_frac} of images is used for evaluation
        * "uniform": samples are uniformly selected from the sequence
    returns: (train_dataset, eval_dataset)
    """
    images_all = sorted([fname for fname in os.listdir(scene_path / IMAGES_DIR) if "frame" in fname])
    poses_all = np.loadtxt(scene_path / POSES_FILENAME)
    poses_all = poses_all.reshape((-1, 4, 4))
    assert len(images_all) == poses_all.shape[0], f"number of frames found ({len(self.images_all)}) should be equal to firs dimension of poses array ({poses.shape[0]})"
    n = len(images_all)
        
    indexes = list(range(n))
    if mode == 'uniform':
        indexes_eval = set(random.sample(indexes, int(eval_frac * n)))
    elif mode == 'tail':
        indexes_eval = set(range(n - int(n * eval_frac), n))
    else:
        raise ValueError("mode should be either 'tail' or 'uniform'")
    indexes_train = list(set(indexes) - indexes_eval)
    indexes_eval = list(indexes_eval)
    return (
        ReconstructionDataset(poses_all[indexes_train], [images_all[ix] for ix in indexes_train], scene_path / IMAGES_DIR),
        ReconstructionDataset(poses_all[indexes_eval], [images_all[ix] for ix in indexes_eval], scene_path / IMAGES_DIR)
    )
