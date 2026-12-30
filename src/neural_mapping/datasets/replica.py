from pathlib import Path
import json
from typing import Tuple, Literal, List, Optional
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

DEFAULT_EVAL_FRAC = 0.2
DEFAULT_SPLIT_MODE = "periodic"
DEFAULT_GLOBAL_EVAL_IMAGES = 24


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
        images_path: Path,
        frame_indices: Optional[List[int]] = None,
    ):
        self.images_all = image_list
        self.images_root = images_path
        self.poses = poses
        self.frame_indices = (
            [int(i) for i in frame_indices]
            if frame_indices is not None
            else list(range(len(image_list)))
        )

    def __len__(self):
        return len(self.images_all)

    def __getitem__(self, ix):
        pic = Image.open(self.images_root / self.images_all[ix])
        return self.poses[ix], np.array(pic)


def load_normalized_scene(
    scene_path: Path,
) -> Tuple[np.ndarray, List[str], Path, SceneNormalization]:
    """
    Loads sorted frame filenames and camera poses for a Replica scene and
    applies a single global SceneNormalization into the [0, 1]^3 unit cube.
    """
    scene_path = Path(scene_path)
    images_dir = scene_path / IMAGES_DIR
    images_all = sorted([
        fname for fname in os.listdir(images_dir)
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

    return poses_all, images_all, images_dir, normalization


def compute_global_split_indices(
    num_frames: int,
    eval_frac: float = DEFAULT_EVAL_FRAC,
    mode: Literal["periodic", "uniform_spaced", "tail", "uniform"] = DEFAULT_SPLIT_MODE,
) -> Tuple[List[int], List[int]]:
    """
    Compute a single global train/eval split on the full trajectory before
    any multi-robot partitioning.

    Modes:
        * "periodic": deterministic periodic hold-out (e.g., eval_frac=0.2
          holds out every 5th frame: [4, 9, 14, ...], 4 train / 1 eval).
        * "uniform_spaced": evenly spaced frames via np.linspace.
        * "tail": last `eval_frac` proportion of frames.
        * "uniform": random sample without replacement.
    """
    if num_frames < 2:
        raise ValueError(f"num_frames must be >= 2, got {num_frames}")
    if not (0.0 < eval_frac < 1.0):
        raise ValueError(f"eval_frac must be in (0, 1), got {eval_frac}")

    indexes = list(range(num_frames))

    if mode == "periodic":
        stride = round(1.0 / eval_frac)
        if stride >= 2 and abs(eval_frac - 1.0 / stride) < 1e-6:
            indexes_eval = [i for i in range(num_frames) if (i + 1) % stride == 0]
        else:
            num_eval = max(1, min(num_frames - 1, int(round(num_frames * eval_frac))))
            indexes_eval = sorted(
                set(np.linspace(0, num_frames - 1, num=num_eval, dtype=int).tolist())
            )
    elif mode == "uniform_spaced":
        num_eval = max(1, min(num_frames - 1, int(num_frames * eval_frac)))
        indexes_eval = sorted(
            set(np.linspace(0, num_frames - 1, num=num_eval, dtype=int).tolist())
        )
    elif mode == "tail":
        num_eval = max(1, min(num_frames - 1, int(num_frames * eval_frac)))
        indexes_eval = list(range(num_frames - num_eval, num_frames))
    elif mode == "uniform":
        num_eval = max(1, min(num_frames - 1, int(eval_frac * num_frames)))
        indexes_eval = sorted(random.sample(indexes, num_eval))
    else:
        raise ValueError(
            "mode should be 'periodic', 'uniform_spaced', 'tail' or 'uniform'"
        )

    eval_set = set(indexes_eval)
    indexes_train = [i for i in indexes if i not in eval_set]

    assert len(set(indexes_train) & eval_set) == 0
    assert len(indexes_train) + len(indexes_eval) == num_frames

    return indexes_train, indexes_eval


def select_global_eval_indices(
    global_eval_indices: List[int],
    max_images: Optional[int] = DEFAULT_GLOBAL_EVAL_IMAGES,
) -> List[int]:
    """
    Deterministically select the exact same subset of global evaluation frame
    indices across Centralized, Independent, and Cooperative runs.
    """
    if len(global_eval_indices) == 0:
        raise ValueError("No global evaluation indices available")

    if max_images is None or max_images <= 0 or max_images >= len(global_eval_indices):
        return [int(i) for i in global_eval_indices]

    positions = np.unique(
        np.linspace(0, len(global_eval_indices) - 1, max_images, dtype=int)
    )
    return [int(global_eval_indices[p]) for p in positions]


def train_eval_sets(
    scene_path: Path,
    eval_frac: float = DEFAULT_EVAL_FRAC,
    mode: Literal["periodic", "uniform_spaced", "tail", "uniform"] = DEFAULT_SPLIT_MODE,
) -> Tuple[Dataset, Dataset, SceneNormalization]:
    """
    produces train and eval datasets from given path, with camera poses
    normalized into the [0, 1]^3 cube.

    eval_frac: proportion of images in eval set

    mode: image sampling mode:
        * "periodic": deterministic periodic hold-out (default; 80/20 -> every 5th frame)
        * "uniform_spaced": evaluation frames evenly spaced via linspace
        * "tail": last {eval_frac} of images is used for evaluation
        * "uniform": samples are randomly selected from the sequence

    returns: (train_dataset, eval_dataset, normalization) - normalization
    maps world coordinates to the unit cube and back
    """
    poses_all, images_all, images_dir, normalization = load_normalized_scene(scene_path)
    indexes_train, indexes_eval = compute_global_split_indices(
        len(images_all),
        eval_frac=eval_frac,
        mode=mode,
    )

    return (
        ReconstructionDataset(
            poses_all[indexes_train],
            [images_all[ix] for ix in indexes_train],
            images_dir,
            frame_indices=indexes_train,
        ),
        ReconstructionDataset(
            poses_all[indexes_eval],
            [images_all[ix] for ix in indexes_eval],
            images_dir,
            frame_indices=indexes_eval,
        ),
        normalization,
    )
