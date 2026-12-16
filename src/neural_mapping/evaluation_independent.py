import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import lpips
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from neural_mapping.datasets.partition import PartitionedDataset
from neural_mapping.datasets.replica import ReconstructionDataset
from neural_mapping.evaluation import compute_lpips, compute_psnr, compute_ssim
from neural_mapping.rendering import render_image
from neural_mapping.visualization import save_render_comparisons


def _select_eval_positions(dataset_len: int, max_images: int) -> List[int]:
    """Select deterministic, evenly-spaced positions within an eval dataset."""
    if dataset_len == 0 or max_images <= 0:
        return []
    count = min(max_images, dataset_len)
    return [int(p) for p in np.linspace(0, dataset_len - 1, count, dtype=int)]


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
):
    """Evaluate a single model on a fixed list of dataset positions."""
    net.eval()
    frame_results = []
    renders = []

    for pos in tqdm(positions, desc=desc):
        cam_pose, target_image = dataset[pos]
        cam_pose = torch.as_tensor(cam_pose).float()
        target = torch.as_tensor(target_image).float() / 255.0

        pred = render_image(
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

    summary = {
        "num_images": len(frame_results),
        "psnr": float(np.mean([r["psnr"] for r in frame_results])),
        "ssim": float(np.mean([r["ssim"] for r in frame_results])),
        "lpips": float(np.mean([r["lpips"] for r in frame_results])),
    }
    return summary, frame_results, renders


@torch.no_grad()
def evaluate_independent(
    models: List,
    occupancy_grids: Optional[List],
    partitioned: PartitionedDataset,
    cam_config: dict,
    max_images_per_robot: int = 5,
    max_boundary_images: int = 6,
    chunk_size: int = 1024,
    device: str = "cuda",
    sampling_mode: str = "occupancy",
) -> Dict:
    """
    Evaluate every robot's model on every robot's held-out observations
    (building N x N cross-robot matrices for PSNR, SSIM, and LPIPS) and on
    held-out frames near trajectory segment boundaries.
    """
    n_robots = partitioned.num_robots
    if len(models) != n_robots:
        raise ValueError(f"Expected {n_robots} models, got {len(models)}")
    if occupancy_grids is None:
        occupancy_grids = [None] * n_robots

    lpips_metric = lpips.LPIPS(net="alex").to(device)
    lpips_metric.eval()

    # Pre-select identical evaluation frames per segment and for boundaries.
    segment_positions = {
        robot.robot_id: _select_eval_positions(
            len(robot.eval_dataset), max_images_per_robot
        )
        for robot in partitioned.robots
    }
    selected_eval_frames = {
        f"robot_{robot.robot_id}": [
            int(robot.eval_indices[p])
            for p in segment_positions[robot.robot_id]
        ]
        for robot in partitioned.robots
    }

    boundary_positions = _select_eval_positions(
        len(partitioned.boundary_dataset), max_boundary_images
    )
    selected_boundary_frames = [
        int(partitioned.boundary_indices[p]) for p in boundary_positions
    ]

    psnr_matrix = np.zeros((n_robots, n_robots), dtype=float)
    ssim_matrix = np.zeros((n_robots, n_robots), dtype=float)
    lpips_matrix = np.zeros((n_robots, n_robots), dtype=float)

    pair_results = {}
    own_segment_renders = {}
    boundary_results = {}
    boundary_renders = {}

    for i, net in enumerate(models):
        occ_grid = occupancy_grids[i]

        for j, target_robot in enumerate(partitioned.robots):
            positions = segment_positions[j]
            if not positions:
                raise ValueError(f"No evaluation images selected for robot {j}")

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

        if boundary_positions:
            b_summary, b_frames, b_renders = _evaluate_on_positions(
                net=net,
                dataset=partitioned.boundary_dataset,
                frame_indices=partitioned.boundary_indices,
                positions=boundary_positions,
                cam_config=cam_config,
                lpips_metric=lpips_metric,
                chunk_size=chunk_size,
                device=device,
                sampling_mode=sampling_mode,
                occupancy_grid=occ_grid,
                collect_renders=True,
                desc=f"Eval model R{i} on boundary",
            )
            boundary_results[f"robot_{i}"] = {
                "summary": b_summary,
                "frames": b_frames,
            }
            boundary_renders[i] = b_renders

    diag_mask = np.eye(n_robots, dtype=bool)
    off_diag_mask = ~diag_mask

    aggregate = {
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
    }

    if boundary_results:
        aggregate["boundary_mean"] = {
            "psnr": float(
                np.mean([v["summary"]["psnr"] for v in boundary_results.values()])
            ),
            "ssim": float(
                np.mean([v["summary"]["ssim"] for v in boundary_results.values()])
            ),
            "lpips": float(
                np.mean([v["summary"]["lpips"] for v in boundary_results.values()])
            ),
        }

    return {
        "matrices": {
            "psnr": psnr_matrix.tolist(),
            "ssim": ssim_matrix.tolist(),
            "lpips": lpips_matrix.tolist(),
        },
        "aggregate": aggregate,
        "selected_eval_frames": selected_eval_frames,
        "selected_boundary_frames": selected_boundary_frames,
        "pair_results": pair_results,
        "boundary_results": boundary_results,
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
    plt.title(f"Independent Training Loss ({len(histories)} Robots)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "training_loss_all_robots.png", dpi=150)
    plt.close()


def save_independent_evaluation(eval_output: Dict, results_dir: Path) -> None:
    """Persist cross-robot matrices, boundary metrics, plots, and renders."""
    results_dir = Path(results_dir)
    eval_dir = results_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    for metric_name, matrix in eval_output["matrices"].items():
        _save_matrix_csv(matrix, eval_dir / f"{metric_name}_matrix.csv")

    serializable = {
        "matrices": eval_output["matrices"],
        "aggregate": eval_output["aggregate"],
        "selected_eval_frames": eval_output["selected_eval_frames"],
        "selected_boundary_frames": eval_output["selected_boundary_frames"],
        "pair_results": eval_output["pair_results"],
        "boundary_results": eval_output["boundary_results"],
    }
    with open(eval_dir / "evaluation_summary.json", "w") as f:
        json.dump(serializable, f, indent=4)

    plot_cross_robot_matrices(eval_output["matrices"], eval_dir)

    for robot_id, renders in eval_output["own_segment_renders"].items():
        save_render_comparisons(renders, results_dir / f"robot_{robot_id}")

    for robot_id, renders in eval_output["boundary_renders"].items():
        save_render_comparisons(
            renders, results_dir / f"robot_{robot_id}" / "boundary"
        )
