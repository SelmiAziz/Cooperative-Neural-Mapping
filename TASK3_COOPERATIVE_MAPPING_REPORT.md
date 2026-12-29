# Task 3 Report: Cooperative Multi-Robot Consensus Neural Mapping

**Project 12 — Cooperative Neural Implicit Mapping with Hash Grids (Sapienza University of Rome)**  
**Scene:** Replica `office0` (2,000 RGB-D/Pose frames)  
**Branch:** `task2-independent-mapping`  
**Execution Environment:** Google Colab — NVIDIA Tesla T4 GPU

---

## 1. Executive Summary

This report documents the implementation and experimental evaluation of **Task 3: Cooperative Multi-Robot Consensus Neural Mapping**, extending the Task 2 independent baseline (`TASK2_INDEPENDENT_BASELINE_REPORT.md`) with decentralized inter-robot weight exchange over communication graphs (`complete` and `ring`) using an Augmented Lagrangian (`dual`) consensus objective.

Using the exact same **5-epoch** training budget as the Task 2 Independent baseline (`rho = 1e-4`, `sync_every = 150`), Cooperative Consensus Mapping **decisively outperforms the Independent baseline across all $N \in \{2, 3, 4\}$**:
- **Dramatic cross-robot generalization gain:** Off-Diagonal Mean PSNR improves by **`+5.02 dB`** at $N=2$ (`22.99 → 28.01 dB`), **`+6.44 dB`** at $N=3$ (`19.81 → 26.25 dB` for `complete`; **`+6.49 dB`** to `26.30 dB` for `ring`), and **`+6.42 dB`** at $N=4$ (`19.61 → 26.03 dB` for `complete`; **`+5.74 dB`** to `25.35 dB` for `ring`).
- **Stronger segment-boundary reconstruction:** Boundary Mean PSNR improves by **`+1.13 dB`** at $N=2$ (`27.65 → 28.78 dB`), **`+3.50 dB`** at $N=3$ (`23.92 → 27.42 dB`), and **`+4.97 dB`** at $N=4$ (`22.95 → 27.92 dB`).
- **Preserved local (diagonal) quality:** Diagonal Mean PSNR stays within `~0.26–1.13 dB` of the unconstrained Independent baseline (`28.48` vs `28.74 dB` at $N=2$; `27.33` vs `28.25 dB` at $N=3$; `27.26` vs `28.39 dB` at $N=4$), while `N=2` even surpasses Independent in Diagonal SSIM (`0.8381` vs `0.8346`).
- **Topology efficiency (`ring` vs `complete` at $N=4$):** Switching from `complete` (6 edges) to `ring` (4 edges) cuts total communication by **33.3%** (`57.75 MiB → 38.50 MiB`) while still outperforming Independent by `+5.74 dB` off-diagonal and `+4.36 dB` at boundaries.

---

## 2. Implementation & Experimental Setup

### 2.1 Pipeline Architecture
Three new modules implement distributed consensus training on top of the Task 2 partitioning and evaluation utilities:
- **`src/neural_mapping/consensus.py`**:
  - `build_communication_graph()`: constructs undirected `complete`, `ring`, or `line` topologies. In `ring`, robot $i$ connects only to $(i-1) \bmod N$ and $(i+1) \bmod N$ (identical to `complete` for $N=3$, sparser for $N \ge 4$).
  - `ConsensusCoordinator`: manages `dual` (Augmented Lagrangian with `float32` dual variables $\lambda_i$ clipped to `[-10.0, 10.0]`), `penalty`, and `fedavg` modes, computes `compute_consensus_loss()`, tracks edge L2 disagreement, and logs exact bidirectional `communication_cost_bytes`.
- **`src/neural_mapping/training_cooperative.py`**:
  - `train_cooperative()`: runs synchronous communication rounds every `sync_every = 150` local optimization steps. Each robot maintains its own `NGPWithHashEncoding`, Adam optimizer, and `OccupancyGrid` on its local trajectory segment, optimizing `total_loss = mse_loss + cons_loss`.
- **`main_cooperative.py`**:
  - Reuses `partition_replica_dataset()` and `evaluate_independent()` on the exact same held-out evaluation and boundary frames as Task 2, saving `metrics.json`, `consensus_convergence.png`, `training_loss_all_robots.png`, and `evaluation/cross_robot_matrices.png`.

### 2.2 Hyperparameters

| Parameter | Value |
| :--- | :--- |
| Scene | `office0` (2,000 frames total) |
| Number of Robots ($N$) | `2`, `3`, `4` |
| Graph Topologies | `complete` ($N=2,3,4$), `ring` ($N=3,4$) |
| Consensus Mode / Penalty $\rho$ | `dual` / `1e-4` (`dual_clip = 10.0`) |
| Sync Interval (`sync_every`) | `150` local steps per round |
| Epochs per Robot | `5` (identical to Task 2 Independent baseline) |
| Sampling Mode | `occupancy` ($128^3$ `OccupancyGrid`, local per robot) |
| Rays per Iteration / Chunk Size | `1,000` / `1,024` |
| Model Parameters | `78,848` (`0.3008 MiB` per model) |

---

## 3. Training, Communication & Resource Metrics

### 3.1 Summary Across Topologies and Robot Counts

| Topology | $N$ | Edges | Rounds | Total Comm. (MiB / Bytes) | Final L2 Disagreement | Train Time (s) | Peak VRAM (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `complete` | **2** | 1 | 32 | `19.25 MiB` (`20,185,088 B`) | `13.0518` | `258.72` | `286.38` |
| `complete` | **3** | 3 | 22 | `39.70 MiB` (`41,631,744 B`) | `11.2513` | `262.91` | `299.79` |
| `complete` | **4** | 6 | 16 | `57.75 MiB` (`60,555,264 B`) | `5.6750` | `264.68` | `310.12` |
| `ring` | **3** | 3 | 22 | `39.70 MiB` (`41,631,744 B`) | `11.2179` | `259.76` | `299.79` |
| `ring` | **4** | 4 | 16 | `38.50 MiB` (`40,370,176 B`) | `9.0986` | `265.29` | `310.12` |

### 3.2 Final Epoch Per-Robot Losses & Sampling

| Config | Robot | Final MSE Loss | Final Consensus Loss | Avg Samples / Ray |
| :--- | :---: | :---: | :---: | :---: |
| `complete` ($N=2$) | `robot_0` / `robot_1` | `0.001559` / `0.002018` | `0.041017` / `0.041595` | `66.95` / `62.19` |
| `complete` ($N=3$) | `robot_0` / `1` / `2` | `0.001670` / `0.002415` / `0.002067` | `0.009292` / `0.007692` / `0.008290` | `65.24` / `73.04` / `60.32` |
| `complete` ($N=4$) | `robot_0` / `1` / `2` / `3` | `0.002090` / `0.001769` / `0.003019` / `0.002444` | `0.000276` / `0.000180` / `0.000503` / `0.000259` | `71.55` / `81.59` / `71.61` / `70.05` |
| `ring` ($N=3$) | `robot_0` / `1` / `2` | `0.001665` / `0.002414` / `0.002070` | `0.009266` / `0.007701` / `0.008195` | `65.26` / `72.94` / `60.42` |
| `ring` ($N=4$) | `robot_0` / `1` / `2` / `3` | `0.002289` / `0.001905` / `0.003263` / `0.002693` | `0.013564` / `0.013530` / `0.013687` / `0.013692` | `69.77` / `76.31` / `67.68` / `66.90` |

### 3.3 Training Loss & Consensus Convergence Plots

![Training Loss Complete N=2](results/cooperative/occupancy/complete/n2/training_loss_all_robots.png)
*Figure 1: Training loss curves for `complete`, $N = 2$.*

![Consensus Convergence Complete N=4](results/cooperative/occupancy/complete/n4/consensus_convergence.png)
*Figure 2: Consensus L2 disagreement and cumulative communication for `complete`, $N = 4$ (final L2 = `5.6750`, total comm = `57.75 MiB`).*

![Consensus Convergence Ring N=4](results/cooperative/occupancy/ring/n4/consensus_convergence.png)
*Figure 3: Consensus L2 disagreement and cumulative communication for `ring`, $N = 4$ (final L2 = `9.0986`, total comm = `38.50 MiB`).*

---

## 4. Cross-Robot & Boundary Evaluation Results

### 4.1 Aggregate Metrics

| Topology | $N$ | Diagonal Mean (Own-Segment) | Off-Diagonal Mean (Cross-Robot) | Boundary Mean |
| :--- | :---: | :--- | :--- | :--- |
| `complete` | **2** | **PSNR 28.48 dB** \| SSIM **0.8381** \| LPIPS **0.5004** | **PSNR 28.01 dB** \| SSIM **0.8358** \| LPIPS **0.5016** | **PSNR 28.78 dB** \| SSIM **0.8303** \| LPIPS **0.4910** |
| `complete` | **3** | **PSNR 27.33 dB** \| SSIM **0.8173** \| LPIPS **0.5515** | **PSNR 26.25 dB** \| SSIM **0.8105** \| LPIPS **0.5579** | **PSNR 27.42 dB** \| SSIM **0.8466** \| LPIPS **0.5729** |
| `complete` | **4** | **PSNR 27.26 dB** \| SSIM **0.8167** \| LPIPS **0.5581** | **PSNR 26.03 dB** \| SSIM **0.8073** \| LPIPS **0.5650** | **PSNR 27.92 dB** \| SSIM **0.8477** \| LPIPS **0.5336** |
| `ring` | **3** | **PSNR 27.31 dB** \| SSIM **0.8170** \| LPIPS **0.5511** | **PSNR 26.30 dB** \| SSIM **0.8104** \| LPIPS **0.5571** | **PSNR 27.39 dB** \| SSIM **0.8466** \| LPIPS **0.5730** |
| `ring` | **4** | **PSNR 26.96 dB** \| SSIM **0.8131** \| LPIPS **0.5592** | **PSNR 25.35 dB** \| SSIM **0.8011** \| LPIPS **0.5657** | **PSNR 27.31 dB** \| SSIM **0.8386** \| LPIPS **0.5312** |

### 4.2 Cross-Robot PSNR Matrices ($N \times N$)

- **`complete` ($N=2$):**
  ```text
  [[29.32, 26.89],
   [29.14, 27.65]]
  ```
- **`complete` ($N=3$):**
  ```text
  [[27.87, 25.86, 25.98],
   [27.16, 26.87, 25.76],
   [26.83, 25.91, 27.25]]
  ```
- **`complete` ($N=4$):**
  ```text
  [[27.55, 27.23, 24.48, 25.87],
   [26.27, 28.47, 25.40, 25.64],
   [26.23, 27.86, 26.29, 25.55],
   [26.37, 26.82, 24.66, 26.71]]
  ```
- **`ring` ($N=4$):**
  ```text
  [[27.10, 27.00, 23.62, 25.59],
   [25.98, 28.28, 25.02, 24.46],
   [25.27, 27.04, 26.08, 25.17],
   [25.55, 25.93, 23.55, 26.40]]
  ```

![Cross-Robot Matrices Complete N=2](results/cooperative/occupancy/complete/n2/evaluation/cross_robot_matrices.png)
*Figure 4: Cross-robot PSNR, SSIM, and LPIPS matrices for `complete`, $N = 2$.*

![Cross-Robot Matrices Complete N=4](results/cooperative/occupancy/complete/n4/evaluation/cross_robot_matrices.png)
*Figure 5: Cross-robot PSNR, SSIM, and LPIPS matrices for `complete`, $N = 4$.*

![Cross-Robot Matrices Ring N=4](results/cooperative/occupancy/ring/n4/evaluation/cross_robot_matrices.png)
*Figure 6: Cross-robot PSNR, SSIM, and LPIPS matrices for `ring`, $N = 4$.*

---

## 5. Comparison: Task 2 (Independent) vs. Task 3 (Cooperative)

| Method | $N$ | Comm. (MiB) | Diag PSNR (dB) | Off-Diag PSNR (dB) | Diag–Off Gap | Boundary PSNR (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Independent (Task 2) | **2** | `0.00` | `28.74` | `22.99` | `5.75 dB` | `27.65` |
| **Cooperative `complete` (Task 3)** | **2** | **`19.25`** | `28.48` | **`28.01` (+5.02)** | **`0.47 dB`** | **`28.78` (+1.13)** |
| Independent (Task 2) | **3** | `0.00` | `28.25` | `19.81` | `8.44 dB` | `23.92` |
| **Cooperative `complete` (Task 3)** | **3** | **`39.70`** | `27.33` | **`26.25` (+6.44)** | **`1.08 dB`** | **`27.42` (+3.50)** |
| **Cooperative `ring` (Task 3)** | **3** | **`39.70`** | `27.31` | **`26.30` (+6.49)** | **`1.01 dB`** | **`27.39` (+3.47)** |
| Independent (Task 2) | **4** | `0.00` | `28.39` | `19.61` | `8.78 dB` | `22.95` |
| **Cooperative `complete` (Task 3)** | **4** | **`57.75`** | `27.26` | **`26.03` (+6.42)** | **`1.23 dB`** | **`27.92` (+4.97)** |
| **Cooperative `ring` (Task 3)** | **4** | **`38.50`** | `26.96` | **`25.35` (+5.74)** | **`1.61 dB`** | **`27.31` (+4.36)** |

### Key Takeaways & Hyperparameter Sensitivity
1. **Bridging the Cross-Robot Generalization Gap:** With the same 5-epoch budget, Cooperative Consensus reduces the Diagonal–Off-Diagonal PSNR gap from `5.75–8.78 dB` (Independent) down to **`0.47–1.61 dB`**, while boosting Off-Diagonal PSNR by **`+5.02` to `+6.49 dB`** and Boundary PSNR by **`+1.13` to `+4.97 dB`**.
2. **Hyperparameter Sensitivity (`rho` & `sync_every`):** An earlier run with stiff consensus (`rho = 0.01`, `sync_every = 50`) caused `consensus_loss` to dominate `mse_loss`, resulting in severe underfitting (`17.78–21.17 dB` diagonal). Relaxing the penalty to `rho = 1e-4` and syncing every `150` steps allows local geometry to converge (`mse_loss ~ 0.0016–0.0033`) while maintaining strong global consensus and cutting communication overhead by `3x`.
3. **Communication–Accuracy Trade-off (`complete` vs `ring`):** At $N=4$, `ring` saves **33.3%** communication (`38.50` vs `57.75 MiB`) with only a `0.68 dB` difference in off-diagonal PSNR (`25.35` vs `26.03 dB`).
