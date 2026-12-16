from dataclasses import dataclass
from pathlib import Path
from typing import List
import os

import numpy as np

from neural_mapping.datasets.replica import (
    IMAGES_DIR,
    POSES_FILENAME,
    ReconstructionDataset,
    SceneNormalization,
    scene_normalization,
)


SUPPORTED_NUM_ROBOTS = (2, 3, 4)


@dataclass
class RobotPartition:
    """Dataset partition and original frame indices for a single robot."""

    robot_id: int
    segment_start: int
    segment_end: int
    train_indices: List[int]
    eval_indices: List[int]
    train_dataset: ReconstructionDataset
    eval_dataset: ReconstructionDataset


@dataclass
class PartitionedDataset:
    """Global-normalized multi-robot trajectory partition."""

    num_robots: int
    total_frames: int
    normalization: SceneNormalization
    robots: List[RobotPartition]
    eval_indices_all: List[int]
    boundary_indices: List[int]
    boundary_dataset: ReconstructionDataset


def _deterministic_segment_split(
    segment_indices: np.ndarray,
    eval_frac: float,
) -> tuple[List[int], List[int]]:
    """
    Deterministically split a contiguous segment of original frame indices
    into non-overlapping train and eval lists distributed across the segment.
    """
    seg_len = len(segment_indices)
    if seg_len < 2:
        raise ValueError(f"Segment too short to split: length={seg_len}")

    num_eval = max(1, min(seg_len - 1, int(round(seg_len * eval_frac))))
    eval_positions = np.unique(
        np.linspace(0, seg_len - 1, num_eval, dtype=int)
    )
    eval_mask = np.zeros(seg_len, dtype=bool)
    eval_mask[eval_positions] = True

    eval_indices = [int(idx) for idx in segment_indices[eval_mask]]
    train_indices = [int(idx) for idx in segment_indices[~eval_mask]]
    return train_indices, eval_indices


def _select_boundary_eval_indices(
    robots: List[RobotPartition],
    boundary_window: int,
) -> List[int]:
    """
    Collect held-out evaluation frame indices close to segment boundaries.
    """
    boundary_points = [robot.segment_end for robot in robots[:-1]]
    boundary_indices = set()

    for robot in robots:
        for idx in robot.eval_indices:
            if any(abs(idx - b) <= boundary_window for b in boundary_points):
                boundary_indices.add(idx)

    return sorted(boundary_indices)


def partition_replica_dataset(
    scene_path: Path,
    num_robots: int = 2,
    eval_frac: float = 0.3,
    boundary_window: int = 25,
) -> PartitionedDataset:
    """
    Partition an ordered Replica trajectory into `num_robots` contiguous,
    non-overlapping segments using a single global scene normalization.

    Held-out evaluation frames are selected deterministically across every
    robot segment, preserving original frame indices and zero train/eval overlap.
    """
    if num_robots not in SUPPORTED_NUM_ROBOTS:
        raise ValueError(
            f"num_robots must be one of {SUPPORTED_NUM_ROBOTS}, got {num_robots}"
        )
    if not (0.0 < eval_frac < 1.0):
        raise ValueError(f"eval_frac must be in (0, 1), got {eval_frac}")

    scene_path = Path(scene_path)
    images_dir = scene_path / IMAGES_DIR
    images_all = sorted(
        fname for fname in os.listdir(images_dir) if "frame" in fname
    )
    poses_all = np.loadtxt(scene_path / POSES_FILENAME).reshape((-1, 4, 4))

    if len(images_all) != poses_all.shape[0]:
        raise ValueError(
            f"Frame count mismatch: {len(images_all)} images vs "
            f"{poses_all.shape[0]} poses"
        )

    # Apply the same global scene normalization to the entire trajectory.
    normalization = scene_normalization(scene_path)
    poses_all = normalization.normalize_poses(poses_all)

    total_frames = len(images_all)
    segments = np.array_split(np.arange(total_frames), num_robots)

    robots: List[RobotPartition] = []
    eval_indices_all: List[int] = []

    for robot_id, segment in enumerate(segments):
        train_indices, eval_indices = _deterministic_segment_split(
            segment, eval_frac=eval_frac
        )
        assert set(train_indices).isdisjoint(eval_indices)

        train_ds = ReconstructionDataset(
            poses_all[train_indices],
            [images_all[ix] for ix in train_indices],
            images_dir,
        )
        eval_ds = ReconstructionDataset(
            poses_all[eval_indices],
            [images_all[ix] for ix in eval_indices],
            images_dir,
        )

        robots.append(
            RobotPartition(
                robot_id=robot_id,
                segment_start=int(segment[0]),
                segment_end=int(segment[-1]),
                train_indices=train_indices,
                eval_indices=eval_indices,
                train_dataset=train_ds,
                eval_dataset=eval_ds,
            )
        )
        eval_indices_all.extend(eval_indices)

    boundary_indices = _select_boundary_eval_indices(
        robots, boundary_window=boundary_window
    )
    boundary_ds = ReconstructionDataset(
        poses_all[boundary_indices],
        [images_all[ix] for ix in boundary_indices],
        images_dir,
    )

    return PartitionedDataset(
        num_robots=num_robots,
        total_frames=total_frames,
        normalization=normalization,
        robots=robots,
        eval_indices_all=sorted(eval_indices_all),
        boundary_indices=boundary_indices,
        boundary_dataset=boundary_ds,
    )
