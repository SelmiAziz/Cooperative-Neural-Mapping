from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np

from neural_mapping.datasets.replica import (
    DEFAULT_EVAL_FRAC,
    DEFAULT_SPLIT_MODE,
    ReconstructionDataset,
    SceneNormalization,
    compute_global_split_indices,
    load_normalized_scene,
)


SUPPORTED_NUM_ROBOTS = (2, 3, 4)
DEFAULT_BOUNDARY_K = 5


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
class BoundaryPartition:
    """Symmetric boundary evaluation set shared by two neighbouring robots."""

    boundary_id: int
    left_robot_id: int
    right_robot_id: int
    split_frame: int
    before_indices: List[int]
    after_indices: List[int]
    frame_indices: List[int]
    dataset: ReconstructionDataset


@dataclass
class PartitionedDataset:
    """Global-normalized multi-robot trajectory partition with global split."""

    num_robots: int
    total_frames: int
    eval_frac: float
    split_mode: str
    boundary_k: int
    normalization: SceneNormalization
    global_train_indices: List[int]
    global_eval_indices: List[int]
    robots: List[RobotPartition]
    boundaries: List[BoundaryPartition]
    eval_indices_all: List[int]
    boundary_indices: List[int]
    boundary_dataset: ReconstructionDataset


def partition_replica_dataset(
    scene_path: Path,
    num_robots: int = 4,
    eval_frac: float = DEFAULT_EVAL_FRAC,
    split_mode: str = DEFAULT_SPLIT_MODE,
    boundary_k: int = DEFAULT_BOUNDARY_K,
) -> PartitionedDataset:
    """
    Partition an ordered Replica trajectory into `num_robots` contiguous,
    non-overlapping segments under a single global scene normalization and a
    single global train/eval split computed BEFORE partitioning.

    Every boundary between consecutive robots (k, k+1) selects exactly
    `boundary_k` global held-out frames immediately before the split point
    and `boundary_k` immediately after it.
    """
    if num_robots not in SUPPORTED_NUM_ROBOTS:
        raise ValueError(
            f"num_robots must be one of {SUPPORTED_NUM_ROBOTS}, got {num_robots}"
        )
    if not (0.0 < eval_frac < 1.0):
        raise ValueError(f"eval_frac must be in (0, 1), got {eval_frac}")
    if boundary_k < 1:
        raise ValueError(f"boundary_k must be >= 1, got {boundary_k}")

    poses_all, images_all, images_dir, normalization = load_normalized_scene(
        scene_path
    )
    total_frames = len(images_all)

    # Step 1: Compute the global train/eval split ONCE on the full trajectory.
    global_train_indices, global_eval_indices = compute_global_split_indices(
        total_frames,
        eval_frac=eval_frac,
        mode=split_mode,
    )
    global_train_set = set(global_train_indices)
    global_eval_set = set(global_eval_indices)

    # Step 2: Split full ordered sequence into N contiguous segments and
    # intersect each segment with the global train/eval sets.
    segments = np.array_split(np.arange(total_frames), num_robots)

    robots: List[RobotPartition] = []
    for robot_id, segment in enumerate(segments):
        train_indices = [int(ix) for ix in segment if int(ix) in global_train_set]
        eval_indices = [int(ix) for ix in segment if int(ix) in global_eval_set]

        if not train_indices or not eval_indices:
            raise ValueError(
                f"Robot {robot_id} segment [{int(segment[0])}..{int(segment[-1])}] "
                f"has empty split (train={len(train_indices)}, eval={len(eval_indices)})"
            )
        assert set(train_indices).isdisjoint(global_eval_set)

        train_ds = ReconstructionDataset(
            poses_all[train_indices],
            [images_all[ix] for ix in train_indices],
            images_dir,
            frame_indices=train_indices,
        )
        eval_ds = ReconstructionDataset(
            poses_all[eval_indices],
            [images_all[ix] for ix in eval_indices],
            images_dir,
            frame_indices=eval_indices,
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

    union_train = sorted(ix for r in robots for ix in r.train_indices)
    union_eval = sorted(ix for r in robots for ix in r.eval_indices)
    assert union_train == global_train_indices
    assert union_eval == global_eval_indices

    # Step 3: Build symmetric per-boundary held-out evaluation sets
    # (exactly K global eval frames before and K after each split point).
    boundaries: List[BoundaryPartition] = []
    for b_id in range(num_robots - 1):
        left = robots[b_id]
        right = robots[b_id + 1]

        if len(left.eval_indices) < boundary_k or len(right.eval_indices) < boundary_k:
            raise ValueError(
                f"Insufficient global eval frames for boundary ({b_id}, {b_id + 1}) "
                f"with K={boundary_k}: left={len(left.eval_indices)}, "
                f"right={len(right.eval_indices)}"
            )

        before_indices = list(left.eval_indices[-boundary_k:])
        after_indices = list(right.eval_indices[:boundary_k])
        frame_indices = before_indices + after_indices

        assert len(before_indices) == boundary_k
        assert len(after_indices) == boundary_k
        assert all(idx in global_eval_set for idx in frame_indices)

        b_ds = ReconstructionDataset(
            poses_all[frame_indices],
            [images_all[ix] for ix in frame_indices],
            images_dir,
            frame_indices=frame_indices,
        )

        boundaries.append(
            BoundaryPartition(
                boundary_id=b_id,
                left_robot_id=left.robot_id,
                right_robot_id=right.robot_id,
                split_frame=int(left.segment_end),
                before_indices=before_indices,
                after_indices=after_indices,
                frame_indices=frame_indices,
                dataset=b_ds,
            )
        )

    boundary_indices = sorted({ix for b in boundaries for ix in b.frame_indices})
    boundary_ds = ReconstructionDataset(
        poses_all[boundary_indices],
        [images_all[ix] for ix in boundary_indices],
        images_dir,
        frame_indices=boundary_indices,
    )

    return PartitionedDataset(
        num_robots=num_robots,
        total_frames=total_frames,
        eval_frac=eval_frac,
        split_mode=split_mode,
        boundary_k=boundary_k,
        normalization=normalization,
        global_train_indices=global_train_indices,
        global_eval_indices=global_eval_indices,
        robots=robots,
        boundaries=boundaries,
        eval_indices_all=list(global_eval_indices),
        boundary_indices=boundary_indices,
        boundary_dataset=boundary_ds,
    )
