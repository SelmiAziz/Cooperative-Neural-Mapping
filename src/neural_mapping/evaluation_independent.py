import csv
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional

import lpips
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from neural_mapping.datasets.partition import PartitionedDataset
from neural_mapping.datasets.replica import (
    DEFAULT_GLOBAL_EVAL_IMAGES,
    ReconstructionDataset,
    select_global_eval_indices,
)
from neural_mapping.evaluation import compute_lpips, compute_psnr, compute_ssim
from neural_mapping.rendering import render_image
from neural_mapping.visualization import save_render_comparisons


def _summarize_frames(frames: List[Dict]) -> Dict:
    """Compute mean PSNR, SSIM, and LPIPS across a list of frame records."""
    if not frames:
        return {
            "num_images": 0,
            "psnr": 0.0,
            "ssim": 0.0,
            "lpips": 0.0,
        }
    return {
        "num_images": len(frames),
        "psnr": float(np.mean([r["psnr"] for r in frames])),
        "ssim": float(np.mean([r["ssim"] for r in frames])),
        "lpips": float(np.mean([r["lpips"] for r in frames])),
    }


def _select_global_eval_by_segment(
    partitioned: PartitionedDataset,
    max_global_eval_images: Optional[int],
) -> tuple[List[int], Dict[int, List[int]], Dict[str, List[int]]]:
    """
    Select a single global list of held-out evaluation frames and map them
    into each robot segment's eval dataset positions.
    """
    selected_global = select_global_eval_indices(
        partitioned.global_eval_indices,
        max_images=max_global_eval_images,
    )
    selected_set = set(selected_global)

    segment_positions: Dict[int, List[int]] = {}
    selected_eval_frames: Dict[str, List[int]] = {}

    for robot in partitioned.robots:
        positions = [
            pos
            for pos, frame_id in enumerate(robot.eval_indices)
            if frame_id in selected_set
        ]
        if not positions:
            raise ValueError(
                f"No global evaluation frames fell in robot {robot.robot_id} segment "
                f"[{robot.segment_start}..{robot.segment_end}]"
            )
        segment_positions[robot.robot_id] = positions
        selected_eval_frames[f"robot_{robot.robot_id}"] = [
            int(robot.eval_indices[pos]) for pos in positions
        ]

    union_selected = sorted(
        fid for fids in selected_eval_frames.values() for fid in fids
    )
    assert union_selected == sorted(selected_global)

    return selected_global, segment_positions, selected_eval_frames


@torch.no_grad()
def _evaluate_on_positions(
    net,
    dataset: ReconstructionDataset,
    frame_indices: List[int],
    positions: List[int],
    cam_config: dict,
    lpips_metric,
    chunk_size: int = 1024,
    device: str = "cuda",
    sampling_mode: str = "occupancy",
    occupancy_grid=None,
    collect_renders: bool = False,
    desc: str = "Evaluation",
    render_fn: Callable = render_image,
):
    """Evaluate a single model on a fixed list of dataset positions."""
    net.eval()
    frame_results = []
    renders = []

    for pos in tqdm(positions, desc=desc):
        cam_pose, target_image = dataset[pos]
        cam_pose = torch.as_tensor(cam_pose).float()
        target = torch.as_tensor(target_image).float() / 255.0

        pred = render_fn(
            net,
            cam_pose,
            cam_config,
            chunk_size=chunk_size,
            device=device,
            sampling_mode=sampling_mode,
            occupancy_grid=occupancy_grid,
        )

        if pred.shape != target.shape:
            raise ValueError("Prediction and target shapes differ")

        orig_frame = int(frame_indices[pos])
        frame_results.append(
            {
                "frame": orig_frame,
                "psnr": compute_psnr(pred, target),
                "ssim": compute_ssim(pred, target),
                "lpips": compute_lpips(pred, target, lpips_metric, device),
            }
        )

        if collect_renders:
            renders.append(
                {
                    "frame": orig_frame,
                    "prediction": pred,
                    "ground_truth": target,
                }
            )

    summary = _summarize_frames(frame_results)
    return summary, frame_results, renders


@torch.no_grad()
def evaluate_independent(
    models: List,
    occupancy_grids: Optional[List],
    partitioned: PartitionedDataset,
    cam_config: dict,
    max_global_eval_images: Optional[int] = DEFAULT_GLOBAL_EVAL_IMAGES,
    chunk_size: int = 1024,
    device: str = "cuda",
    sampling_mode: str = "occupancy",
    render_fn: Callable = render_image,
    lpips_metric=None,
) -> Dict:
    """
    Evaluate every robot's model under the Dec 30 TA evaluation protocol:
    - Q1/Q2: Shared global evaluation frame set selected once before partitioning.
    - Q3: N x N cross-robot matrices + per-robot breakdown separating
      own_segment, other_segments_mean, and all_segments_mean.
    - Q4: Symmetric per-boundary evaluation (K global eval frames before and K
      after each split point), evaluating both neighbouring robots.
    - Q5: Oracle global score (owner robot per interior segment; better of the
      two neighbouring robots by PSNR on boundary frames).
    """
    n_robots = partitioned.num_robots
    if len(models) != n_robots:
        raise ValueError(f"Expected {n_robots} models, got {len(models)}")
    if occupancy_grids is None:
        occupancy_grids = [None] * n_robots

    if lpips_metric is None:
        lpips_metric = lpips.LPIPS(net="alex").to(device)
    if hasattr(lpips_metric, "eval"):
        lpips_metric.eval()

    selected_global_eval_frames, segment_positions, selected_eval_frames = (
        _select_global_eval_by_segment(partitioned, max_global_eval_images)
    )

    psnr_matrix = np.zeros((n_robots, n_robots), dtype=float)
    ssim_matrix = np.zeros((n_robots, n_robots), dtype=float)
    lpips_matrix = np.zeros((n_robots, n_robots), dtype=float)

    pair_results: Dict[str, Dict] = {}
    own_segment_renders: Dict[int, List[Dict]] = {}

    for i, net in enumerate(models):
        occ_grid = occupancy_grids[i]

        for j, target_robot in enumerate(partitioned.robots):
            positions = segment_positions[j]
            is_own = i == j
            summary, frame_metrics, renders = _evaluate_on_positions(
                net=net,
                dataset=target_robot.eval_dataset,
                frame_indices=target_robot.eval_indices,
                positions=positions,
                cam_config=cam_config,
                lpips_metric=lpips_metric,
                chunk_size=chunk_size,
                device=device,
                sampling_mode=sampling_mode,
                occupancy_grid=occ_grid,
                collect_renders=is_own,
                desc=f"Eval model R{i} on data R{j}",
                render_fn=render_fn,
            )

            psnr_matrix[i, j] = summary["psnr"]
            ssim_matrix[i, j] = summary["ssim"]
            lpips_matrix[i, j] = summary["lpips"]

            pair_results[f"model_{i}_on_robot_{j}"] = {
                "summary": summary,
                "frames": frame_metrics,
            }
            if is_own:
                own_segment_renders[i] = renders

    # Q3: Per-robot breakdown keeping own_segment separate from other segments.
    per_robot: Dict[str, Dict] = {}
    for i in range(n_robots):
        own_frames = pair_results[f"model_{i}_on_robot_{i}"]["frames"]
        other_frames = [
            fr
            for j in range(n_robots)
            if j != i
            for fr in pair_results[f"model_{i}_on_robot_{j}"]["frames"]
        ]
        all_frames = own_frames + other_frames

        per_robot[f"robot_{i}"] = {
            "own_segment": _summarize_frames(own_frames),
            "other_segments_mean": _summarize_frames(other_frames),
            "all_segments_mean": _summarize_frames(all_frames),
        }

    # Q4: Symmetric per-boundary evaluation (both neighbouring robots on shared 2K set).
    per_boundary: Dict[str, Dict] = {}
    boundary_renders: Dict[str, Dict[str, List[Dict]]] = {}
    all_boundary_robot_frames: List[Dict] = []
    all_boundary_oracle_frames: List[Dict] = []

    for b in partitioned.boundaries:
        b_key = f"boundary_{b.left_robot_id}_{b.right_robot_id}"
        k = len(b.before_indices)
        all_pos = list(range(len(b.frame_indices)))

        robot_entries: Dict[str, Dict] = {}
        b_renders: Dict[str, List[Dict]] = {}
        pair_frames_by_robot: Dict[int, List[Dict]] = {}

        for rid in (b.left_robot_id, b.right_robot_id):
            b_summary, b_frames, renders = _evaluate_on_positions(
                net=models[rid],
                dataset=b.dataset,
                frame_indices=b.frame_indices,
                positions=all_pos,
                cam_config=cam_config,
                lpips_metric=lpips_metric,
                chunk_size=chunk_size,
                device=device,
                sampling_mode=sampling_mode,
                occupancy_grid=occupancy_grids[rid],
                collect_renders=True,
                desc=f"Eval model R{rid} on {b_key}",
                render_fn=render_fn,
            )
            robot_entries[f"robot_{rid}"] = {
                "summary": b_summary,
                "before_summary": _summarize_frames(b_frames[:k]),
                "after_summary": _summarize_frames(b_frames[k:]),
                "frames": b_frames,
            }
            b_renders[f"robot_{rid}"] = renders
            pair_frames_by_robot[rid] = b_frames
            all_boundary_robot_frames.extend(b_frames)

        left_frames = pair_frames_by_robot[b.left_robot_id]
        right_frames = pair_frames_by_robot[b.right_robot_id]
        pair_mean = _summarize_frames(left_frames + right_frames)

        oracle_frames: List[Dict] = []
        for idx in range(len(b.frame_indices)):
            lf = left_frames[idx]
            rf = right_frames[idx]
            if lf["psnr"] >= rf["psnr"]:
                chosen, chosen_rid = lf, b.left_robot_id
            else:
                chosen, chosen_rid = rf, b.right_robot_id
            oracle_entry = {
                "frame": int(chosen["frame"]),
                "selected_robot": int(chosen_rid),
                "candidate_robots": [int(b.left_robot_id), int(b.right_robot_id)],
                "psnr": float(chosen["psnr"]),
                "ssim": float(chosen["ssim"]),
                "lpips": float(chosen["lpips"]),
            }
            oracle_frames.append(oracle_entry)
            all_boundary_oracle_frames.append(oracle_entry)

        per_boundary[b_key] = {
            "boundary_id": int(b.boundary_id),
            "left_robot_id": int(b.left_robot_id),
            "right_robot_id": int(b.right_robot_id),
            "split_frame": int(b.split_frame),
            "before_indices": [int(i) for i in b.before_indices],
            "after_indices": [int(i) for i in b.after_indices],
            "frame_indices": [int(i) for i in b.frame_indices],
            "robots": robot_entries,
            "pair_mean": pair_mean,
            "oracle": {
                **_summarize_frames(oracle_frames),
                "frames": oracle_frames,
            },
        }
        boundary_renders[b_key] = b_renders

    boundary_evaluation = {
        "boundary_k": int(partitioned.boundary_k),
        "per_boundary": per_boundary,
        "aggregate": {
            "mean": _summarize_frames(all_boundary_robot_frames),
            "oracle_mean": _summarize_frames(all_boundary_oracle_frames),
        },
    }

    # Q5: Oracle-based global score over selected_global_eval_frames.
    frame_owner: Dict[int, int] = {}
    for robot in partitioned.robots:
        for fid in selected_eval_frames[f"robot_{robot.robot_id}"]:
            frame_owner[int(fid)] = int(robot.robot_id)

    frame_boundary_pair: Dict[int, tuple[int, int, int]] = {}
    for b in partitioned.boundaries:
        for fid in b.frame_indices:
            fid_int = int(fid)
            dist = abs(fid_int - int(b.split_frame))
            prev = frame_boundary_pair.get(fid_int)
            if prev is None or dist < prev[2]:
                frame_boundary_pair[fid_int] = (
                    int(b.left_robot_id),
                    int(b.right_robot_id),
                    dist,
                )

    pair_frame_lookup: Dict[tuple[int, int, int], Dict] = {}
    for i in range(n_robots):
        for j in range(n_robots):
            for fr in pair_results[f"model_{i}_on_robot_{j}"]["frames"]:
                pair_frame_lookup[(i, j, int(fr["frame"]))] = fr

    oracle_global_frames: List[Dict] = []
    num_boundary_in_global = 0
    for fid in selected_global_eval_frames:
        fid_int = int(fid)
        owner_r = frame_owner[fid_int]
        b_info = frame_boundary_pair.get(fid_int)
        if b_info is not None:
            left_r, right_r, _ = b_info
            lf = pair_frame_lookup[(left_r, owner_r, fid_int)]
            rf = pair_frame_lookup[(right_r, owner_r, fid_int)]
            if lf["psnr"] >= rf["psnr"]:
                chosen, chosen_rid = lf, left_r
            else:
                chosen, chosen_rid = rf, right_r
            is_boundary = True
            candidates = [left_r, right_r]
            num_boundary_in_global += 1
        else:
            chosen = pair_frame_lookup[(owner_r, owner_r, fid_int)]
            chosen_rid = owner_r
            is_boundary = False
            candidates = [owner_r]

        oracle_global_frames.append(
            {
                "frame": fid_int,
                "owner_robot": owner_r,
                "selected_robot": int(chosen_rid),
                "is_boundary": is_boundary,
                "candidate_robots": candidates,
                "psnr": float(chosen["psnr"]),
                "ssim": float(chosen["ssim"]),
                "lpips": float(chosen["lpips"]),
            }
        )

    oracle_summary = _summarize_frames(oracle_global_frames)
    oracle_global = {
        **oracle_summary,
        "num_boundary_frames": num_boundary_in_global,
        "selection_criterion": (
            "max_psnr_between_neighboring_robots_on_boundary_else_owner_robot"
        ),
        "note": (
            "Optimistic upper bound: selecting the better neighbouring robot on "
            "boundary frames requires ground-truth images and is not autonomously "
            "achievable."
        ),
        "frames": oracle_global_frames,
    }

    diag_mask = np.eye(n_robots, dtype=bool)
    off_diag_mask = ~diag_mask

    aggregate: Dict = {
        "diagonal_mean": {
            "psnr": float(psnr_matrix[diag_mask].mean()),
            "ssim": float(ssim_matrix[diag_mask].mean()),
            "lpips": float(lpips_matrix[diag_mask].mean()),
        },
        "off_diagonal_mean": {
            "psnr": float(psnr_matrix[off_diag_mask].mean()),
            "ssim": float(ssim_matrix[off_diag_mask].mean()),
            "lpips": float(lpips_matrix[off_diag_mask].mean()),
        },
        "all_robots_global_mean": {
            "psnr": float(
                np.mean([v["all_segments_mean"]["psnr"] for v in per_robot.values()])
            ),
            "ssim": float(
                np.mean([v["all_segments_mean"]["ssim"] for v in per_robot.values()])
            ),
            "lpips": float(
                np.mean([v["all_segments_mean"]["lpips"] for v in per_robot.values()])
            ),
        },
        "oracle_global": {
            "num_images": oracle_global["num_images"],
            "num_boundary_frames": oracle_global["num_boundary_frames"],
            "psnr": oracle_global["psnr"],
            "ssim": oracle_global["ssim"],
            "lpips": oracle_global["lpips"],
        },
    }

    if per_boundary:
        aggregate["boundary_mean"] = boundary_evaluation["aggregate"]["mean"]
        aggregate["boundary_oracle_mean"] = boundary_evaluation["aggregate"][
            "oracle_mean"
        ]

    return {
        "matrices": {
            "psnr": psnr_matrix.tolist(),
            "ssim": ssim_matrix.tolist(),
            "lpips": lpips_matrix.tolist(),
        },
        "per_robot": per_robot,
        "aggregate": aggregate,
        "oracle_global": oracle_global,
        "boundary_evaluation": boundary_evaluation,
        "selected_global_eval_frames": [int(f) for f in selected_global_eval_frames],
        "selected_eval_frames": selected_eval_frames,
        "pair_results": pair_results,
        "own_segment_renders": own_segment_renders,
        "boundary_renders": boundary_renders,
    }


def _save_matrix_csv(matrix: List[List[float]], path: Path) -> None:
    """Save an N x N evaluation matrix to CSV with robot row/col headers."""
    n = len(matrix)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model\\target"] + [f"robot_{j}" for j in range(n)])
        for i, row in enumerate(matrix):
            writer.writerow([f"robot_{i}"] + [f"{val:.6f}" for val in row])


def _save_per_robot_csv(per_robot: Dict[str, Dict], path: Path) -> None:
    """Save per-robot own / other / all-segments breakdown to CSV."""
    fieldnames = [
        "robot_id",
        "own_num_images",
        "own_psnr",
        "own_ssim",
        "own_lpips",
        "other_num_images",
        "other_psnr",
        "other_ssim",
        "other_lpips",
        "all_num_images",
        "all_psnr",
        "all_ssim",
        "all_lpips",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for robot_key, entry in per_robot.items():
            own = entry["own_segment"]
            other = entry["other_segments_mean"]
            all_seg = entry["all_segments_mean"]
            writer.writerow(
                {
                    "robot_id": robot_key,
                    "own_num_images": own["num_images"],
                    "own_psnr": f"{own['psnr']:.6f}",
                    "own_ssim": f"{own['ssim']:.6f}",
                    "own_lpips": f"{own['lpips']:.6f}",
                    "other_num_images": other["num_images"],
                    "other_psnr": f"{other['psnr']:.6f}",
                    "other_ssim": f"{other['ssim']:.6f}",
                    "other_lpips": f"{other['lpips']:.6f}",
                    "all_num_images": all_seg["num_images"],
                    "all_psnr": f"{all_seg['psnr']:.6f}",
                    "all_ssim": f"{all_seg['ssim']:.6f}",
                    "all_lpips": f"{all_seg['lpips']:.6f}",
                }
            )


def _save_boundary_csv(boundary_eval: Dict, path: Path) -> None:
    """Save symmetric per-boundary metrics to CSV."""
    fieldnames = [
        "boundary",
        "left_robot",
        "right_robot",
        "split_frame",
        "num_frames",
        "pair_mean_psnr",
        "pair_mean_ssim",
        "pair_mean_lpips",
        "oracle_psnr",
        "oracle_ssim",
        "oracle_lpips",
        "left_psnr",
        "left_ssim",
        "left_lpips",
        "right_psnr",
        "right_ssim",
        "right_lpips",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for b_key, entry in boundary_eval["per_boundary"].items():
            lr = entry["left_robot_id"]
            rr = entry["right_robot_id"]
            ls = entry["robots"][f"robot_{lr}"]["summary"]
            rs = entry["robots"][f"robot_{rr}"]["summary"]
            pm = entry["pair_mean"]
            oc = entry["oracle"]
            writer.writerow(
                {
                    "boundary": b_key,
                    "left_robot": lr,
                    "right_robot": rr,
                    "split_frame": entry["split_frame"],
                    "num_frames": len(entry["frame_indices"]),
                    "pair_mean_psnr": f"{pm['psnr']:.6f}",
                    "pair_mean_ssim": f"{pm['ssim']:.6f}",
                    "pair_mean_lpips": f"{pm['lpips']:.6f}",
                    "oracle_psnr": f"{oc['psnr']:.6f}",
                    "oracle_ssim": f"{oc['ssim']:.6f}",
                    "oracle_lpips": f"{oc['lpips']:.6f}",
                    "left_psnr": f"{ls['psnr']:.6f}",
                    "left_ssim": f"{ls['ssim']:.6f}",
                    "left_lpips": f"{ls['lpips']:.6f}",
                    "right_psnr": f"{rs['psnr']:.6f}",
                    "right_ssim": f"{rs['ssim']:.6f}",
                    "right_lpips": f"{rs['lpips']:.6f}",
                }
            )


def _save_oracle_csv(oracle_global: Dict, path: Path) -> None:
    """Save frame-by-frame oracle global selections and scores to CSV."""
    fieldnames = [
        "frame",
        "owner_robot",
        "selected_robot",
        "is_boundary",
        "candidate_robots",
        "psnr",
        "ssim",
        "lpips",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in oracle_global["frames"]:
            writer.writerow(
                {
                    "frame": row["frame"],
                    "owner_robot": row["owner_robot"],
                    "selected_robot": row["selected_robot"],
                    "is_boundary": row["is_boundary"],
                    "candidate_robots": ",".join(
                        str(r) for r in row["candidate_robots"]
                    ),
                    "psnr": f"{row['psnr']:.6f}",
                    "ssim": f"{row['ssim']:.6f}",
                    "lpips": f"{row['lpips']:.6f}",
                }
            )


def plot_cross_robot_matrices(matrices: Dict, output_dir: Path) -> None:
    """Plot N x N cross-robot heatmaps for PSNR, SSIM, and LPIPS."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("psnr", "PSNR (dB) - Higher is better", "viridis", ".2f"),
        ("ssim", "SSIM - Higher is better", "viridis", ".4f"),
        ("lpips", "LPIPS - Lower is better", "viridis_r", ".4f"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    n = len(matrices["psnr"])
    labels = [f"R{k}" for k in range(n)]

    for ax, (key, title, cmap, fmt) in zip(axes, specs):
        mat = np.array(matrices[key], dtype=float)
        im = ax.imshow(mat, cmap=cmap)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Target Segment")
        ax.set_ylabel("Robot Model")
        ax.set_title(title)

        mid = (mat.min() + mat.max()) / 2.0
        for i in range(n):
            for j in range(n):
                color = "white" if mat[i, j] < mid else "black"
                ax.text(
                    j,
                    i,
                    format(mat[i, j], fmt),
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=9,
                )
        fig.colorbar(im, ax=ax, fraction=0.046)

    fig.tight_layout()
    fig.savefig(output_dir / "cross_robot_matrices.png", dpi=150)
    plt.close(fig)


def plot_multi_robot_training_loss(
    histories: List[List[dict]],
    output_dir: Path,
    title: Optional[str] = None,
) -> None:
    """Plot training loss curves of all robots on a single figure."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    for robot_id, hist in enumerate(histories):
        epochs = [item["epoch"] + 1 for item in hist]
        losses = [item["train_loss"] for item in hist]
        plt.plot(epochs, losses, marker="o", label=f"Robot {robot_id}")

    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title(title or f"Multi-Robot Training Loss ({len(histories)} Robots)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "training_loss_all_robots.png", dpi=150)
    plt.close()


def save_independent_evaluation(eval_output: Dict, results_dir: Path) -> None:
    """Persist cross-robot matrices, per-robot, boundary, oracle metrics, and renders."""
    results_dir = Path(results_dir)
    eval_dir = results_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    for metric_name, matrix in eval_output["matrices"].items():
        _save_matrix_csv(matrix, eval_dir / f"{metric_name}_matrix.csv")

    _save_per_robot_csv(eval_output["per_robot"], eval_dir / "per_robot_summary.csv")
    _save_boundary_csv(
        eval_output["boundary_evaluation"], eval_dir / "boundary_summary.csv"
    )
    _save_oracle_csv(eval_output["oracle_global"], eval_dir / "oracle_global_frames.csv")

    serializable = {
        "matrices": eval_output["matrices"],
        "per_robot": eval_output["per_robot"],
        "aggregate": eval_output["aggregate"],
        "oracle_global": eval_output["oracle_global"],
        "boundary_evaluation": eval_output["boundary_evaluation"],
        "selected_global_eval_frames": eval_output["selected_global_eval_frames"],
        "selected_eval_frames": eval_output["selected_eval_frames"],
        "pair_results": eval_output["pair_results"],
    }
    with open(eval_dir / "evaluation_summary.json", "w") as f:
        json.dump(serializable, f, indent=4)

    plot_cross_robot_matrices(eval_output["matrices"], eval_dir)

    for robot_id, renders in eval_output["own_segment_renders"].items():
        save_render_comparisons(renders, results_dir / f"robot_{robot_id}")

    for b_key, robot_render_map in eval_output["boundary_renders"].items():
        for r_key, renders in robot_render_map.items():
            save_render_comparisons(
                renders, results_dir / "boundaries" / b_key / r_key
            )
