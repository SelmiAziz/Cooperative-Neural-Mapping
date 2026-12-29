# Task 2 Report: Independent Multi-Robot Neural Mapping Baseline

**Project 12 — Cooperative Neural Implicit Mapping with Hash Grids (Sapienza University of Rome)**  
**Scene:** Replica `office0` (2,000 RGB-D/Pose frames)  
**Branch:** `task2-independent-mapping`  
**Execution Environment:** Google Colab — NVIDIA Tesla T4 GPU

---

## 1. Executive Summary

This report documents the implementation and experimental evaluation of **Task 2: Independent Multi-Robot Baseline** for cooperative neural implicit mapping. The goal of this baseline is to establish a zero-communication reference point (`communication_cost_bytes = 0`) by partitioning a single-room camera trajectory (`office0`) into $N \in \{2, 3, 4\}$ contiguous, non-overlapping segments and training an independent Instant-NGP-style neural radiance field (`NGPWithHashEncoding`) per robot.

Across all configurations ($N = 2, 3, 4$), each robot successfully reconstructs its own assigned trajectory segment with consistent local quality (**Diagonal Mean PSNR: 28.25–28.74 dB**). However, without inter-robot communication, individual models fail to generalize to other robots' regions (**Off-Diagonal Mean PSNR drops to 22.99 dB for $N=2$ and 19.61 dB for $N=4$**) and suffer noticeable degradation near segment handoff boundaries (**Boundary Mean PSNR drops from 27.65 dB at $N=2$ to 22.95 dB at $N=4$**). These quantitative and qualitative results quantify the exact gap that cooperative mapping methods (Tasks 3+) must bridge.

---

## 2. Implementation & Experimental Setup

### 2.1 Pipeline Architecture
Three new modules were added on branch `task2-independent-mapping` without altering the centralized Task 1 pipeline (`main.py`, `replica.py`):
- **`src/neural_mapping/datasets/partition.py`**: Splits the 2,000-frame trajectory into $N$ contiguous, non-overlapping segments using a single **shared global `SceneNormalization`** (`[0, 1]^3` unit cube) derived from `office0_mesh.ply`. Performs a deterministic train/eval split (`eval_frac = 0.3`) distributed evenly across each robot's segment and identifies held-out frames within `boundary_window = 25` frames of inter-robot transitions.
- **`src/neural_mapping/evaluation_independent.py`**: Evaluates every trained robot model $\theta_i$ against the fixed held-out evaluation frames of every robot $\mathcal{D}_j^{\text{test}}$, producing $N \times N$ cross-robot matrices for **PSNR**, **SSIM**, and **LPIPS**, plus boundary-frame metrics and side-by-side render comparisons.
- **`main_independent.py`**: Sequentially trains $N$ independent models and occupancy grids on a single GPU, logging per-robot training time, peak GPU VRAM, model size, sampling efficiency, and evaluation summaries.

### 2.2 Hyperparameters & Model Footprint

| Parameter | Value |
| :--- | :--- |
| Scene | `office0` (2,000 frames total) |
| Number of Robots ($N$) | `2`, `3`, `4` |
| Epochs per Robot | `5` |
| Sampling Mode | `occupancy` ($128^3$ `OccupancyGrid`, `2,097,152` cells, `10.0 MiB`) |
| Rays per Iteration / Chunk Size | `1,000` / `1,024` |
| Eval Split / Boundary Window | `0.30` (deterministic, `seed = 2137`) / `±25` frames |
| Eval Frames per Robot / Boundary | `5` per robot / `6` boundary frames |
| Model Architecture (`NGPWithHashEncoding`) | `78,848` trainable parameters (`0.3008 MiB` weights, `317,455 B` checkpoint) |
| Communication Cost | **`0` bytes** (all runs) |

---

## 3. Per-Robot Training & Resource Metrics

### 3.1 $N = 2$ Robots
| Robot | Frame Range | Train / Eval Frames | Train Time (s) | Peak VRAM (MiB) | Avg Samples/Ray | Sample Reduction | Final Occ. Ratio | Final MSE Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `robot_0` | `[0, 999]` | `700 / 300` | `94.92` | `266.93` | `123.87` | `87.90%` | `0.3153` | `0.001292` |
| `robot_1` | `[1000, 1999]` | `700 / 300` | `92.32` | `284.54` | `107.92` | `89.46%` | `0.2996` | `0.001666` |

### 3.2 $N = 3$ Robots
| Robot | Frame Range | Train / Eval Frames | Train Time (s) | Peak VRAM (MiB) | Avg Samples/Ray | Sample Reduction | Final Occ. Ratio | Final MSE Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `robot_0` | `[0, 666]` | `467 / 200` | `63.11` | `268.37` | `131.63` | `87.15%` | `0.3522` | `0.001406` |
| `robot_1` | `[667, 1333]` | `467 / 200` | `61.79` | `285.65` | `128.17` | `87.48%` | `0.3190` | `0.001676` |
| `robot_2` | `[1334, 1999]` | `466 / 200` | `60.20` | `294.77` | `119.31` | `88.35%` | `0.2990` | `0.001680` |

### 3.3 $N = 4$ Robots
| Robot | Frame Range | Train / Eval Frames | Train Time (s) | Peak VRAM (MiB) | Avg Samples/Ray | Sample Reduction | Final Occ. Ratio | Final MSE Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `robot_0` | `[0, 499]` | `350 / 150` | `49.57` | `271.97` | `150.79` | `85.27%` | `0.3567` | `0.001639` |
| `robot_1` | `[500, 999]` | `350 / 150` | `46.87` | `246.97` | `138.97` | `86.43%` | `0.3278` | `0.001195` |
| `robot_2` | `[1000, 1499]` | `350 / 150` | `48.49` | `296.80` | `138.60` | `86.46%` | `0.3330` | `0.001901` |
| `robot_3` | `[1500, 1999]` | `350 / 150` | `46.98` | `306.42` | `136.93` | `86.63%` | `0.3013` | `0.001541` |

### 3.4 Training Convergence Curves

![Training Loss N=2](results/independent/occupancy/n2/training_loss_all_robots.png)
*Figure 1: Training MSE loss across 5 epochs for $N = 2$ independent robots.*

![Training Loss N=3](results/independent/occupancy/n3/training_loss_all_robots.png)
*Figure 2: Training MSE loss across 5 epochs for $N = 3$ independent robots.*

![Training Loss N=4](results/independent/occupancy/n4/training_loss_all_robots.png)
*Figure 3: Training MSE loss across 5 epochs for $N = 4$ independent robots.*

---

## 4. Cross-Robot & Boundary Evaluation Results

### 4.1 Aggregate Comparison ($N = 2, 3, 4$)

| $N$ | Comm. Cost | Diagonal Mean (Own-Segment) | Off-Diagonal Mean (Cross-Robot) | Boundary Mean | Eval Time (s) |
| :---: | :---: | :--- | :--- | :--- | :---: |
| **2** | `0 B` | **PSNR 28.74 dB** \| SSIM **0.8346** \| LPIPS **0.4972** | PSNR **22.99 dB** \| SSIM **0.7731** \| LPIPS **0.5614** | PSNR **27.65 dB** \| SSIM **0.8189** \| LPIPS **0.4739** | `202.53` |
| **3** | `0 B` | **PSNR 28.25 dB** \| SSIM **0.8190** \| LPIPS **0.5353** | PSNR **19.81 dB** \| SSIM **0.7132** \| LPIPS **0.6313** | PSNR **23.92 dB** \| SSIM **0.7844** \| LPIPS **0.6034** | `373.15` |
| **4** | `0 B` | **PSNR 28.39 dB** \| SSIM **0.8277** \| LPIPS **0.5201** | PSNR **19.61 dB** \| SSIM **0.7256** \| LPIPS **0.6263** | PSNR **22.95 dB** \| SSIM **0.7890** \| LPIPS **0.5659** | `662.36` |

### 4.2 Cross-Robot Evaluation Matrices ($N \times N$)

In each matrix below, row $i$ denotes robot model $\theta_i$ and column $j$ denotes target evaluation segment $\mathcal{D}_j^{\text{test}}$.

#### $N = 2$ Cross-Robot Matrices
![Cross-Robot Matrices N=2](results/independent/occupancy/n2/evaluation/cross_robot_matrices.png)
*Figure 4: PSNR, SSIM, and LPIPS $2 \times 2$ cross-robot evaluation matrices.*

#### $N = 3$ Cross-Robot Matrices
![Cross-Robot Matrices N=3](results/independent/occupancy/n3/evaluation/cross_robot_matrices.png)
*Figure 5: PSNR, SSIM, and LPIPS $3 \times 3$ cross-robot evaluation matrices.*

#### $N = 4$ Cross-Robot Matrices
![Cross-Robot Matrices N=4](results/independent/occupancy/n4/evaluation/cross_robot_matrices.png)
*Figure 6: PSNR, SSIM, and LPIPS $4 \times 4$ cross-robot evaluation matrices.*

---

## 5. Qualitative Rendering Comparison

### 5.1 Own-Segment Reconstruction (In-Distribution)
![Own-Segment Render N=2 Robot 0 Frame 497](results/independent/occupancy/n2/robot_0/renders/comparison_0497.png)
*Figure 7: $N=2$, `robot_0` evaluated on its own held-out frame `0497`. Sharp geometry and texture with minimal absolute RGB error.*

### 5.2 Boundary Frame Reconstruction (Near Segment Transition)
![Boundary Render N=2 Robot 0 Frame 995](results/independent/occupancy/n2/robot_0/boundary/renders/comparison_0995.png)
*Figure 8: $N=2$, `robot_0` evaluated on boundary frame `0995` (near the `999 | 1000` transition).*

![Boundary Render N=4 Robot 0 Frame 982](results/independent/occupancy/n4/robot_0/boundary/renders/comparison_0982.png)
*Figure 9: $N=4$, `robot_0` (trained on frames `0–499`) evaluated on distant boundary frame `0982` (near the `999 | 1000` transition). Severe blurring and ghosting occur because `robot_0` has no observations from that region.*

---

## 6. Key Findings & Interpretation

1. **Strong Local Reconstruction (Diagonal Stability):**  
   Even when the trajectory is split into 4 shorter segments (350 training frames per robot), each robot achieves **28.25–28.74 dB** average diagonal PSNR. Per-robot training time scales down roughly linearly with segment length (~94 s/robot for $N=2$, ~62 s/robot for $N=3$, ~48 s/robot for $N=4$), and peak GPU memory remains compact (~247–306 MiB).

2. **Severe Cross-Robot Generalization Gap (Off-Diagonal Drop):**  
   Because `communication_cost_bytes = 0`, no robot possesses a global map. Off-diagonal PSNR drops by **5.75 dB** at $N=2$ (`22.99` vs. `28.74 dB`), **8.44 dB** at $N=3$ (`19.81` vs. `28.25 dB`), and **8.78 dB** at $N=4$ (`19.61` vs. `28.39 dB`). In the $N=4$ matrix, adjacent segments retain partial visual overlap (`R0→R1`: `21.93 dB`, `R2→R3`: `21.27 dB`), whereas distant pairs degrade sharply (`R0→R2`: `17.89 dB`, `R1→R3`: `17.51 dB`).

3. **Boundary Degradation as $N$ Increases:**  
   As the trajectory is divided into more segments, more handoff boundaries are introduced and each robot observes boundary regions from only one side of the trajectory. Consequently, mean boundary PSNR drops from **27.65 dB** ($N=2$) to **23.92 dB** ($N=3$) and **22.95 dB** ($N=4$).

4. **Baseline Role for Subsequent Tasks:**  
   This independent baseline quantifies the exact trade-off between **zero communication** and **map completeness**. Future cooperative mapping strategies (e.g., parameter averaging, FedAvg, or selective hash-grid/MLP sharing) should be evaluated against these $N \times N$ matrices to demonstrate improved off-diagonal and boundary reconstruction while tracking communication overhead.
