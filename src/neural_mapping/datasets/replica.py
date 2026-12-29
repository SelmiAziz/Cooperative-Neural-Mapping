from pathlib import Path
import json
from typing import Tuple, Literal, List
from dataclasses import dataclass
from torch.utils.data import Dataset
import numpy as np
import os
from PIL import Image
import random


CAM_FILENAME = "cam_params.json"
POSES_FILENAME = "traj.txt"
IMAGES_DIR = "results"
MESH_SUFFIX = "_mesh.ply"
BOUNDS_MARGIN = 1.05


@dataclass
class SceneNormalization:
    """
    uniform (same scale on all axes) affine map from world (metric) coordinates into the [0, 1]^3 cube:
    p_unit = (p_world - offset) * scale
    """
    offset: np.ndarray  # shape=(3,)
    scale: float

    def to_unit(self, pts: np.ndarray) -> np.ndarray:
        return (pts - self.offset) * self.scale

    def to_world(self, pts: np.ndarray) -> np.ndarray:
        return pts / self.scale + self.offset

    def normalize_poses(self, poses: np.ndarray) -> np.ndarray:
        """poses: (N, 4, 4) camera-to-world; only translations change, rotations are kept"""
        poses = poses.copy()
        poses[:, :3, 3] = self.to_unit(poses[:, :3, 3])
        return poses


def mesh_bounds(ply_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """reads vertex positions of a binary little-endian Replica mesh, returns (min_xyz, max_xyz)"""
    n = None
    with open(ply_path, "rb") as f:
        while (line := f.readline().strip()) != b"end_header":
            if line.startswith(b"format"):
                assert line.split()[1] == b"binary_little_endian", f"unsupported ply format: {line}"
            if line.startswith(b"element vertex"):
                n = int(line.split()[-1])

        assert n is not None, f"no vertex element in {ply_path}"

        # vertex layout of Replica meshes: x y z nx ny nz (float32), red green blue (uchar)
        dt = np.dtype([
            ("xyz", "<f4", 3),
            ("normal", "<f4", 3),
            ("rgb", "u1", 3)
        ])

        xyz = np.fromfile(f, dtype=dt, count=n)["xyz"]

    return xyz.min(0).astype(float), xyz.max(0).astype(float)


def scene_normalization(scene_path: Path, margin: float = BOUNDS_MARGIN) -> SceneNormalization:
    """
    fits the scene mesh bounding box (enlarged by margin around its center) into [0, 1]^3,
    expects the mesh at <dataset>/<scene>_mesh.ply next to the <dataset>/<scene>/ directory
    """
    lo, hi = mesh_bounds(scene_path.parent / f"{scene_path.name}{MESH_SUFFIX}")
    center, extent = (lo + hi) / 2, (hi - lo) * margin

    return SceneNormalization(
        offset=center - extent / 2,
        scale=1. / extent.max()
    )


def get_cam_params(ds_path: Path):
    with open(ds_path / CAM_FILENAME, "r") as f:
        return json.load(f)


class ReconstructionDataset(Dataset):
    def __init__(
        self,
        poses: np.ndarray,
        image_list: List[str],
        images_path: Path
    ):
        self.images_all = image_list
        self.images_root = images_path
        self.poses = poses

    def __len__(self):
        return len(self.images_all)

    def __getitem__(self, ix):
        pic = Image.open(self.images_root / self.images_all[ix])
        return self.poses[ix], np.array(pic)


def train_eval_sets(
    scene_path: Path,
    eval_frac: float = 0.3,
    mode: Literal["tail", "uniform", "uniform_spaced"] = "uniform_spaced"
) -> Tuple[Dataset, Dataset, SceneNormalization]:
    """
    produces train and eval datasets from given path, with camera poses
    normalized into the [0, 1]^3 cube.

    eval_frac: proportion of images in eval set

    mode: image sampling mode:
        * "tail": last {eval_frac} of images is used for evaluation
        * "uniform": samples are randomly selected from the sequence
        * "uniform_spaced": evaluation frames are evenly spaced across
          the sequence (default)

    returns: (train_dataset, eval_dataset, normalization) - normalization
    maps world coordinates to the unit cube and back
    """
    images_all = sorted([
        fname for fname in os.listdir(scene_path / IMAGES_DIR)
        if "frame" in fname
    ])

    poses_all = np.loadtxt(scene_path / POSES_FILENAME)
    poses_all = poses_all.reshape((-1, 4, 4))

    normalization = scene_normalization(scene_path)
    poses_all = normalization.normalize_poses(poses_all)

    assert len(images_all) == poses_all.shape[0], (
        f"number of frames found ({len(images_all)}) should be equal "
        f"to first dimension of poses array ({poses_all.shape[0]})"
    )

    n = len(images_all)
    indexes = list(range(n))

    if mode == "uniform":
        indexes_eval = set(
            random.sample(indexes, int(eval_frac * n))
        )

    elif mode == "tail":
        indexes_eval = set(
            range(n - int(n * eval_frac), n)
        )

    elif mode == "uniform_spaced":
        indexes_eval = set(
            np.linspace(
                0,
                n - 1,
                num=int(n * eval_frac),
                dtype=int
            ).tolist()
        )

    else:
        raise ValueError(
            "mode should be 'tail', 'uniform' or 'uniform_spaced'"
        )

    indexes_train = sorted(set(indexes) - indexes_eval)
    indexes_eval = sorted(indexes_eval)

    return (
        ReconstructionDataset(
            poses_all[indexes_train],
            [images_all[ix] for ix in indexes_train],
            scene_path / IMAGES_DIR
        ),
        ReconstructionDataset(
            poses_all[indexes_eval],
            [images_all[ix] for ix in indexes_eval],
            scene_path / IMAGES_DIR
        ),
        normalization
    )
