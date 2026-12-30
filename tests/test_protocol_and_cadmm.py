import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn


# Provide lightweight shims ONLY when optional GPU/metric packages are absent locally.
if importlib.util.find_spec("skimage") is None:
    skimage_mod = types.ModuleType("skimage")
    metrics_mod = types.ModuleType("skimage.metrics")

    def _mock_ssim(target, pred, channel_axis=-1, data_range=1.0):
        mse = float(np.mean((np.asarray(target, dtype=float) - np.asarray(pred, dtype=float)) ** 2))
        return float(max(0.0, min(1.0, 1.0 - mse / (data_range ** 2))))

    metrics_mod.structural_similarity = _mock_ssim
    skimage_mod.metrics = metrics_mod
    sys.modules["skimage"] = skimage_mod
    sys.modules["skimage.metrics"] = metrics_mod

if importlib.util.find_spec("lpips") is None:
    lpips_mod = types.ModuleType("lpips")

    class _MockLPIPS(nn.Module):
        def __init__(self, net="alex"):
            super().__init__()

        def forward(self, pred, target):
            return torch.mean(torch.abs(pred - target))

    lpips_mod.LPIPS = _MockLPIPS
    sys.modules["lpips"] = lpips_mod


from neural_mapping.consensus import (
    ConsensusCoordinator,
    build_communication_graph,
    normalize_consensus_mode,
    normalize_topology,
    sync_initial_weights,
)
from neural_mapping.datasets.partition import partition_replica_dataset
from neural_mapping.datasets.replica import (
    DEFAULT_EVAL_FRAC,
    DEFAULT_GLOBAL_EVAL_IMAGES,
    DEFAULT_SPLIT_MODE,
    compute_global_split_indices,
    select_global_eval_indices,
    train_eval_sets,
)
from neural_mapping.evaluation import evaluate
from neural_mapping.evaluation_independent import (
    evaluate_independent,
    save_independent_evaluation,
)


def _write_binary_ply(ply_path: Path) -> None:
    """Write a minimal binary little-endian Replica-layout PLY bounding [-1, 1]^3."""
    vertices = np.array(
        [
            (-1.0, -1.0, -1.0),
            (1.0, -1.0, -1.0),
            (-1.0, 1.0, -1.0),
            (1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0),
            (1.0, -1.0, 1.0),
            (-1.0, 1.0, 1.0),
            (1.0, 1.0, 1.0),
        ],
        dtype="<f4",
    )
    dt = np.dtype([("xyz", "<f4", 3), ("normal", "<f4", 3), ("rgb", "u1", 3)])
    records = np.zeros(len(vertices), dtype=dt)
    records["xyz"] = vertices
    records["normal"] = np.array([0.0, 0.0, 1.0], dtype="<f4")
    records["rgb"] = np.array([128, 128, 128], dtype="u1")

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(vertices)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")

    with open(ply_path, "wb") as f:
        f.write(header)
        f.write(records.tobytes())


def _make_synthetic_replica_scene(
    root_dir: Path,
    scene_name: str = "office0",
    num_frames: int = 2000,
    size: tuple[int, int] = (4, 4),
) -> tuple[Path, dict]:
    """Create a synthetic Replica-compatible scene with deterministic pixel values."""
    scene_path = root_dir / scene_name
    images_dir = scene_path / "results"
    images_dir.mkdir(parents=True, exist_ok=True)

    _write_binary_ply(root_dir / f"{scene_name}_mesh.ply")

    cam_config = {
        "camera": {
            "w": size[1],
            "h": size[0],
            "fx": float(size[1]),
            "fy": float(size[0]),
            "cx": float(size[1]) / 2.0,
            "cy": float(size[0]) / 2.0,
        }
    }
    (root_dir / "cam_params.json").write_text(json.dumps(cam_config))

    poses = np.tile(np.eye(4, dtype=float), (num_frames, 1, 1))
    poses[:, 0, 3] = np.linspace(-0.5, 0.5, num_frames)
    poses[:, 1, 3] = np.linspace(-0.2, 0.2, num_frames)
    np.savetxt(scene_path / "traj.txt", poses.reshape(num_frames, 16))

    for i in range(num_frames):
        # Encode frame index deterministically into RGB so any mismatch is detected.
        r = i % 256
        g = (i // 256) % 256
        b = (i * 7) % 256
        arr = np.full((size[0], size[1], 3), (r, g, b), dtype=np.uint8)
        Image.fromarray(arr).save(images_dir / f"frame{i:06d}.png")

    return scene_path, cam_config


def test_compute_global_split_indices_periodic_and_modes():
    train_idx, eval_idx = compute_global_split_indices(
        2000, eval_frac=DEFAULT_EVAL_FRAC, mode=DEFAULT_SPLIT_MODE
    )
    assert len(train_idx) == 1600
    assert len(eval_idx) == 400
    assert eval_idx == list(range(4, 2000, 5))
    assert set(train_idx).isdisjoint(eval_idx)
    assert sorted(train_idx + eval_idx) == list(range(2000))

    # Non-reciprocal periodic fallback
    t_fb, e_fb = compute_global_split_indices(100, eval_frac=0.3, mode="periodic")
    assert len(e_fb) == 30
    assert set(t_fb).isdisjoint(e_fb)
    assert sorted(t_fb + e_fb) == list(range(100))

    for mode in ("uniform_spaced", "tail", "uniform"):
        tr, ev = compute_global_split_indices(100, eval_frac=0.2, mode=mode)
        assert len(ev) == 20
        assert set(tr).isdisjoint(ev)
        assert sorted(tr + ev) == list(range(100))

    with pytest.raises(ValueError):
        compute_global_split_indices(1, eval_frac=0.2, mode="periodic")
    with pytest.raises(ValueError):
        compute_global_split_indices(100, eval_frac=0.0, mode="periodic")
    with pytest.raises(ValueError):
        compute_global_split_indices(100, eval_frac=1.0, mode="periodic")
    with pytest.raises(ValueError):
        compute_global_split_indices(100, eval_frac=0.2, mode="unknown")


def test_select_global_eval_indices_balanced_across_robots():
    _, global_eval = compute_global_split_indices(2000, eval_frac=0.2, mode="periodic")
    selected = select_global_eval_indices(global_eval, DEFAULT_GLOBAL_EVAL_IMAGES)

    assert len(selected) == 24
    assert len(set(selected)) == 24
    assert selected == sorted(selected)
    assert set(selected).issubset(set(global_eval))

    for n in (2, 3, 4):
        segments = np.array_split(np.arange(2000), n)
        counts = [sum(1 for idx in selected if idx in set(seg.tolist())) for seg in segments]
        assert counts == [24 // n] * n

    assert select_global_eval_indices(global_eval, None) == global_eval
    assert select_global_eval_indices(global_eval, 0) == global_eval
    assert select_global_eval_indices(global_eval, 9999) == global_eval


def test_partition_global_first_and_symmetric_boundaries(tmp_path):
    scene_path, _ = _make_synthetic_replica_scene(tmp_path, num_frames=2000)

    ds_train, ds_eval, _ = train_eval_sets(
        scene_path, eval_frac=DEFAULT_EVAL_FRAC, mode=DEFAULT_SPLIT_MODE
    )
    assert len(ds_train) == 1600
    assert len(ds_eval) == 400
    assert ds_eval.frame_indices == list(range(4, 2000, 5))

    for n in (2, 3, 4):
        part = partition_replica_dataset(
            scene_path,
            num_robots=n,
            eval_frac=DEFAULT_EVAL_FRAC,
            split_mode=DEFAULT_SPLIT_MODE,
            boundary_k=5,
        )
        assert part.global_train_indices == ds_train.frame_indices
        assert part.global_eval_indices == ds_eval.frame_indices
        assert part.eval_indices_all == ds_eval.frame_indices

        global_eval_set = set(part.global_eval_indices)
        for r in part.robots:
            assert set(r.train_indices).isdisjoint(global_eval_set)
            assert r.train_dataset.frame_indices == r.train_indices
            assert r.eval_dataset.frame_indices == r.eval_indices
            assert len(r.train_indices) + len(r.eval_indices) == (
                r.segment_end - r.segment_start + 1
            )

        assert len(part.boundaries) == n - 1
        for b in part.boundaries:
            assert len(b.before_indices) == 5
            assert len(b.after_indices) == 5
            assert b.frame_indices == b.before_indices + b.after_indices
            assert b.dataset.frame_indices == b.frame_indices
            assert all(idx in global_eval_set for idx in b.frame_indices)
            assert all(idx <= b.split_frame for idx in b.before_indices)
            assert all(idx > b.split_frame for idx in b.after_indices)


def test_evaluate_independent_protocol_and_artifacts(tmp_path, monkeypatch):
    scene_path, cam_config = _make_synthetic_replica_scene(tmp_path, num_frames=2000)
    part = partition_replica_dataset(
        scene_path,
        num_robots=4,
        eval_frac=DEFAULT_EVAL_FRAC,
        split_mode=DEFAULT_SPLIT_MODE,
        boundary_k=5,
    )

    class _DummyRobotModel(nn.Module):
        def __init__(self, robot_id: int, seg_start: int, seg_end: int):
            super().__init__()
            self.robot_id = robot_id
            self.seg_start = seg_start
            self.seg_end = seg_end
            self.anchor = nn.Parameter(torch.zeros(1))

    # Build a deterministic pose->frame lookup for the synthetic scene.
    poses_all = np.loadtxt(scene_path / "traj.txt").reshape((-1, 4, 4))
    norm_poses = part.normalization.normalize_poses(poses_all)

    def _pose_to_frame(cam_pose: torch.Tensor) -> int:
        x_vals = norm_poses[:, 0, 3]
        return int(np.argmin(np.abs(x_vals - float(cam_pose[0, 3].item()))))

    # Make each robot accurate on its own segment except right at segment_end,
    # where the next robot is deliberately better to exercise oracle selection!
    def _mock_render(net, cam_pose, cam_config, **kwargs):
        fid = _pose_to_frame(cam_pose)
        r = fid % 256
        g = (fid // 256) % 256
        b = (fid * 7) % 256
        target = torch.full((4, 4, 3), 0.0, dtype=torch.float32)
        target[..., 0] = r / 255.0
        target[..., 1] = g / 255.0
        target[..., 2] = b / 255.0

        if net.seg_start <= fid <= net.seg_end:
            # Deliberately degrade the owner on boundary_after/before edge frames
            if fid in part.boundaries[0].before_indices and net.robot_id == 0:
                err = 0.25
            else:
                err = 0.02
        elif (
            net.robot_id == 1
            and fid in part.boundaries[0].before_indices
        ):
            err = 0.01  # Neighbor R1 beats owner R0 on boundary_0_1 before_indices
        else:
            err = 0.30
        return (target + err).clamp(0.0, 1.0)

    models = [
        _DummyRobotModel(r.robot_id, r.segment_start, r.segment_end)
        for r in part.robots
    ]

    # Use boundary_k=8 as well to guarantee selected global frames intersect boundaries;
    # first verify with the default partition (boundary_k=5) where eval idx 104 is in boundary_0_1.
    eval_out = evaluate_independent(
        models=models,
        occupancy_grids=None,
        partitioned=part,
        cam_config=cam_config,
        max_global_eval_images=24,
        device="cpu",
        sampling_mode="uniform",
        render_fn=_mock_render,
        lpips_metric=lambda p, t: torch.mean(torch.abs(p - t)),
    )

    expected_global = select_global_eval_indices(part.global_eval_indices, 24)
    assert eval_out["selected_global_eval_frames"] == expected_global

    psnr_mat = np.array(eval_out["matrices"]["psnr"])
    assert psnr_mat.shape == (4, 4)
    assert np.diag(psnr_mat).mean() > psnr_mat[~np.eye(4, dtype=bool)].mean()

    # Q3 per-robot breakdown
    assert set(eval_out["per_robot"].keys()) == {f"robot_{i}" for i in range(4)}
    for i in range(4):
        entry = eval_out["per_robot"][f"robot_{i}"]
        assert entry["own_segment"]["num_images"] == 6
        assert entry["other_segments_mean"]["num_images"] == 18
        assert entry["all_segments_mean"]["num_images"] == 24

    # Q4 symmetric boundaries (only neighbouring robots evaluated)
    per_b = eval_out["boundary_evaluation"]["per_boundary"]
    assert list(per_b.keys()) == ["boundary_0_1", "boundary_1_2", "boundary_2_3"]
    for b_idx, (b_key, b_val) in enumerate(per_b.items()):
        assert list(b_val["robots"].keys()) == [f"robot_{b_idx}", f"robot_{b_idx + 1}"]
        assert b_val["pair_mean"]["num_images"] == 20
        assert b_val["oracle"]["num_images"] == 10
        assert b_val["oracle"]["psnr"] >= b_val["pair_mean"]["psnr"]

    # On boundary_0_1 before_indices, R1 must be chosen over owner R0 by oracle.
    b01_oracle_frames = per_b["boundary_0_1"]["oracle"]["frames"]
    for row in b01_oracle_frames[:5]:
        assert row["selected_robot"] == 1

    # Q5 oracle global score
    og = eval_out["oracle_global"]
    assert og["num_images"] == 24
    assert og["num_boundary_frames"] >= 1
    assert "upper bound" in og["note"].lower()
    for row in og["frames"]:
        if not row["is_boundary"]:
            assert row["selected_robot"] == row["owner_robot"]

    # Save artifacts and check all expected outputs exist
    out_dir = tmp_path / "results_ind"
    save_independent_evaluation(eval_out, out_dir)
    eval_dir = out_dir / "evaluation"
    for fname in [
        "psnr_matrix.csv",
        "ssim_matrix.csv",
        "lpips_matrix.csv",
        "per_robot_summary.csv",
        "boundary_summary.csv",
        "oracle_global_frames.csv",
        "evaluation_summary.json",
        "cross_robot_matrices.png",
    ]:
        p = eval_dir / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty {p}"

    assert (out_dir / "robot_0" / "renders").exists()
    assert (out_dir / "boundaries" / "boundary_0_1" / "robot_0" / "renders").exists()
    assert (out_dir / "boundaries" / "boundary_0_1" / "robot_1" / "renders").exists()

    # Verify centralized evaluate() picks the EXACT same global frame IDs.
    import neural_mapping.evaluation as eval_mod

    monkeypatch.setattr(eval_mod, "render_image", _mock_render)
    _, ds_eval, _ = train_eval_sets(
        scene_path, eval_frac=DEFAULT_EVAL_FRAC, mode=DEFAULT_SPLIT_MODE
    )
    cent_summary, cent_frames, _ = evaluate(
        models[0],
        ds_eval,
        cam_config,
        max_images=24,
        device="cpu",
        sampling_mode="uniform",
    )
    assert cent_summary["selected_eval_frames"] == eval_out["selected_global_eval_frames"]
    assert [f["frame"] for f in cent_frames] == eval_out["selected_global_eval_frames"]


def test_graph_topologies_aliases_and_comm_accounting():
    assert normalize_topology("fully_connected") == "complete"
    assert normalize_topology("full") == "complete"
    assert normalize_topology("cycle") == "ring"
    assert normalize_consensus_mode("dual") == "cadmm"
    assert normalize_consensus_mode("c-admm") == "cadmm"

    adj_ring, edges_ring = build_communication_graph(4, "ring")
    adj_comp, edges_comp = build_communication_graph(4, "fully_connected")

    assert len(edges_ring) == 4
    assert all(len(adj_ring[i]) == 2 for i in range(4))
    assert len(edges_comp) == 6
    assert all(len(adj_comp[i]) == 3 for i in range(4))

    models_ring = [nn.Linear(4, 2) for _ in range(4)]
    models_comp = [nn.Linear(4, 2) for _ in range(4)]
    sync_initial_weights(models_ring)
    sync_initial_weights(models_comp)

    coord_ring = ConsensusCoordinator(models_ring, adj_ring, edges_ring, rho=1e-3, mode="cadmm")
    coord_comp = ConsensusCoordinator(models_comp, adj_comp, edges_comp, rho=1e-3, mode="cadmm")

    assert coord_ring.compute_consensus_error(models_ring) == 0.0
    assert coord_comp.compute_consensus_error(models_comp) == 0.0

    for _ in range(5):
        coord_ring.synchronize(models_ring)
        coord_comp.synchronize(models_comp)

    assert coord_ring.total_comm_bytes == 5 * 2 * 4 * coord_ring.param_bytes_per_model
    assert coord_comp.total_comm_bytes == 5 * 2 * 6 * coord_comp.param_bytes_per_model
    assert coord_ring.total_comm_bytes * 3 == coord_comp.total_comm_bytes * 2


def test_cadmm_dual_sum_conservation():
    torch.manual_seed(42)
    for topology in ("ring", "complete"):
        adj, edges = build_communication_graph(4, topology)
        models = [nn.Linear(5, 3) for _ in range(4)]
        coord = ConsensusCoordinator(
            models, adj, edges, rho=0.5, mode="cadmm", dual_clip=0.0
        )

        for _ in range(5):
            with torch.no_grad():
                for m in models:
                    for p in m.parameters():
                        p.add_(torch.randn_like(p) * 0.2)
            coord.synchronize(models, count_comm=True)

            for k in range(len(coord.dual_vars[0])):
                dual_sum = sum(coord.dual_vars[i][k] for i in range(4))
                assert torch.allclose(
                    dual_sum, torch.zeros_like(dual_sum), atol=1e-4
                ), f"Dual sum violated for {topology} param {k}: max={dual_sum.abs().max()}"


@pytest.mark.parametrize("topology", ["ring", "complete"])
def test_cadmm_convergence_vs_independent(topology):
    torch.manual_seed(123)
    num_robots = 4
    n_samples = 160
    dim = 6

    w_true = torch.tensor([[1.5], [-2.0], [0.8], [1.2], [-0.7], [2.1]])
    b_true = torch.tensor([0.5])

    # Create strongly non-IID per-robot datasets (each robot only observes a subset
    # of coordinates, analogous to partial scene coverage in multi-robot mapping).
    active_cols = [
        [0, 1],
        [1, 2, 3],
        [3, 4],
        [4, 5],
    ]
    xs_list, ys_list = [], []
    for i in range(num_robots):
        xi = torch.zeros(n_samples // num_robots, dim)
        cols = active_cols[i]
        xi[:, cols] = torch.randn(n_samples // num_robots, len(cols)) * 2.0
        yi = xi @ w_true + b_true
        xs_list.append(xi)
        ys_list.append(yi)

    x_all = torch.cat(xs_list, dim=0)
    y_all = torch.cat(ys_list, dim=0)

    # 1. Centralized baseline
    central = nn.Linear(dim, 1)
    opt_c = torch.optim.Adam(central.parameters(), lr=0.05)
    for _ in range(300):
        opt_c.zero_grad()
        loss = nn.functional.mse_loss(central(x_all), y_all)
        loss.backward()
        opt_c.step()
    with torch.no_grad():
        central_mse = float(nn.functional.mse_loss(central(x_all), y_all).item())

    # 2. Independent baseline
    ind_models = [nn.Linear(dim, 1) for _ in range(num_robots)]
    sync_initial_weights(ind_models)
    ind_opts = [torch.optim.Adam(m.parameters(), lr=0.05) for m in ind_models]
    for _ in range(300):
        for i in range(num_robots):
            ind_opts[i].zero_grad()
            loss = nn.functional.mse_loss(ind_models[i](xs_list[i]), ys_list[i])
            loss.backward()
            ind_opts[i].step()
    with torch.no_grad():
        ind_full_mse = float(
            np.mean(
                [
                    nn.functional.mse_loss(m(x_all), y_all).item()
                    for m in ind_models
                ]
            )
        )

    # 3. C-ADMM distributed training (DiNNO Algorithm 1 ordering)
    adj, edges = build_communication_graph(num_robots, topology)
    cadmm_models = [nn.Linear(dim, 1) for _ in range(num_robots)]
    sync_initial_weights(cadmm_models)
    coord = ConsensusCoordinator(
        cadmm_models, adj, edges, rho=0.5, mode="cadmm", dual_clip=0.0
    )
    opts = [torch.optim.Adam(m.parameters(), lr=0.05) for m in cadmm_models]

    errors = []
    for r in range(60):
        if r > 0:
            coord.synchronize(cadmm_models, count_comm=True)
        for _ in range(15):
            for i in range(num_robots):
                opts[i].zero_grad()
                data_loss = nn.functional.mse_loss(
                    cadmm_models[i](xs_list[i]), ys_list[i]
                )
                cons_loss = coord.compute_consensus_loss(i, cadmm_models[i])
                (data_loss + cons_loss).backward()
                opts[i].step()
        errors.append(coord.compute_consensus_error(cadmm_models))

    with torch.no_grad():
        cadmm_mses = [
            float(nn.functional.mse_loss(m(x_all), y_all).item())
            for m in cadmm_models
        ]
        cadmm_full_mse = float(np.mean(cadmm_mses))

    final_err = errors[-1]
    peak_err = max(errors)

    assert peak_err > 0.1
    assert final_err < 0.15, f"{topology}: consensus L2 did not converge ({final_err:.4f})"
    assert final_err < 0.25 * peak_err
    assert ind_full_mse > 1.0, f"Expected non-IID independent MSE to be large, got {ind_full_mse}"
    assert cadmm_full_mse < 0.05 * ind_full_mse, (
        f"{topology}: C-ADMM MSE {cadmm_full_mse:.4f} did not beat independent {ind_full_mse:.4f}"
    )
    assert cadmm_full_mse < central_mse + 0.05
    expected_bytes = 59 * 2 * len(edges) * coord.param_bytes_per_model
    assert coord.total_comm_bytes == expected_bytes
