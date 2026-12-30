# Task 1 Report: Distributed Learning with C-ADMM ($N = 4$)

**Project 12 — Cooperative Neural Implicit Mapping with Hash Grids (Sapienza University of Rome)**  
**Scene:** Replica `office0` (2,000 RGB-D/Pose frames)  
**Branch:** `task1-cadmm-distributed` (implementation commit `944b8f2`)  
**Evaluation Standard:** Dec 30, 2026 TA Evaluation Protocol (Lorenzo)  
**Execution Environment:** Google Colab — NVIDIA Tesla T4 GPU

---

## 1. Executive Summary

This report documents the implementation, protocol alignment, and experimental evaluation of **Next Task 1: Distributed Learning with C-ADMM** (`Cooperative_Neural_Tasks.pdf`) for **$N = 4$ robots** comparing **Ring** (4 edges, degree 2) and **Fully Connected / Complete** (6 edges, degree 3) communication graphs against both the **Centralized** upper bound and the **Independent ($N = 4$)** zero-communication baseline under the official **Dec 30 TA evaluation protocol**.

Using the exact same dataset, global 80/20 periodic split, 24 shared global evaluation frames, model architecture (`NGPWithHashEncoding`, `78,848` parameters), and **5-epoch** training budget (`rho = 1e-4`, `sync_every = 100`, `shared_init = True`):

- **Strong cross-robot generalization gain over Independent ($N = 4$):**
  - Off-Diagonal Mean PSNR improves from **`18.76 dB`** to **`24.97 dB` (+6.22 dB, Ring)** and **`24.99 dB` (+6.23 dB, Complete)**.
  - Off-Diagonal SSIM improves from **`0.7009`** to **`0.7933` (Ring)** and **`0.7976` (Complete)**; LPIPS drops from **`0.6363`** to **`0.5787` (Ring)** and **`0.5776` (Complete)**.
  - All-Robots Global Mean PSNR improves from **`21.30 dB`** to **`25.40 dB` (+4.11 dB, Ring)** and **`25.18 dB` (+3.88 dB, Complete)**.
- **Near-uniform local vs. global map consistency:** The gap between Own-Segment (diagonal) and Other-Segments (off-diagonal) PSNR shrinks from **`10.16 dB`** (Independent) down to **`1.73 dB` (Ring)** and **`0.76 dB` (Complete)**. On distant robot pairs (e.g., `R1 → R3` and `R3 → R1`), PSNR jumps by **`+8.43` to `+9.86 dB`**.
- **Topology trade-off (`Ring` vs. `Complete` at $N = 4$):**
  - **Ring** cuts unicast communication by exactly **33.3%** (`45.72 MiB` / `152` messages vs. `68.58 MiB` / `228` messages) and achieves slightly higher Diagonal (`26.70` vs. `25.75 dB`) and All-Robots Global Mean PSNR (`25.40` vs. `25.18 dB`).
  - **Complete** achieves tighter parameter consensus (`final edge L2 = 1.0336` vs. `1.5985`; `max pairwise L2 = 1.0851` vs. `1.7690`), higher Off-Diagonal SSIM (`0.7976` vs. `0.7933`), and the best **Boundary SSIM (`0.8452`)**.

---

## 2. Evaluation Protocol Compliance (TA Lorenzo — Dec 30, 2026)

All four experiments strictly follow all five TA evaluation rules:

| Rule | Requirement | Implementation & Verification |
| :--- | :--- | :--- |
| **Q1. Shared Global Evaluation Set** | Select held-out evaluation frames once on the full trajectory *before* partitioning; identical across all methods. | Global split computed once in `replica.py` (`compute_global_split_indices`). All 4 runs verified to evaluate the **exact same 24 frames**: `[4, 89, 174, 264, 349, 434, 524, 609, 694, 784, 869, 954, 1044, 1129, 1214, 1304, 1389, 1474, 1564, 1649, 1734, 1824, 1909, 1999]`. |
| **Q2. Uniform Trajectory Split** | Uniform sampling along the trajectory (e.g., 80/20). | **`periodic` 80/20 split**: 4 consecutive training frames followed by 1 held-out frame (`[4, 9, 14, ..., 1999]`), yielding `1,600` train / `400` eval frames globally and exact `400` train / `100` eval frames per robot for $N = 4$. |
| **Q3. Cross-Robot Table & Separated Averages** | Report full $N \times N$ PSNR, SSIM, LPIPS tables and per-robot averages keeping own-segment separate from other segments. | Saved full `4 × 4` matrices (`psnr_matrix.csv`, `ssim_matrix.csv`, `lpips_matrix.csv`) and `per_robot_summary.csv` separating `own_segment` (`6` frames), `other_segments_mean` (`18` frames), and `all_segments_mean` (`24` frames). |
| **Q4. Symmetric Boundary Evaluation** | Pick the same fixed $K$ global eval frames immediately before and after each split point; evaluate both neighbouring robots. | **`K = 5` frames per side** (`10` frames/boundary, `60` robot-frame evals total) around split points `499`, `999`, and `1499`. Saved in `boundary_summary.csv`. |
| **Q5. Oracle Global Score** | Report scene-level Oracle score (owner robot per interior segment; better neighbour on boundary frames) *alongside* per-robot results. | Computed via max-PSNR selection between neighbouring robots on boundary frames (`1/24` boundary frame in global eval set; also `30`-frame `boundary_oracle_mean`) and saved in `oracle_global_frames.csv`. Explicitly labeled as an **optimistic upper bound** requiring ground truth. |

**Justification for $K = 5$:** Under the 80/20 periodic split (1 held-out frame every 5 trajectory frames), $K = 5$ frames per side spans exactly `±25` consecutive frames around each split point (covering `5%` of each 500-frame robot segment). This matches the local handoff zone without overlapping neighbouring boundaries and provides `10` shared frames per boundary (`30` total) for stable variance estimates.

---

## 3. C-ADMM Methodology & Experimental Setup

### 3.1 Node-Based Consensus ADMM (DiNNO / Di-NeRF)
Implemented in `src/neural_mapping/consensus.py` and `src/neural_mapping/training_cooperative.py` following DiNNO Algorithm 1 ordering (`communicate θ^k → dual update p^{k+1} & midpoint m^k → B local Adam steps for θ^{k+1}`):

- **Midpoint target** for robot $i$ with neighbour set $\mathcal{N}_i$ and degree $d_i = |\mathcal{N}_i|$:
  $$m_i^k = \frac{1}{2}\left(\theta_i^k + \frac{1}{d_i}\sum_{j \in \mathcal{N}_i}\theta_j^k\right)$$
- **Local primal consensus objective** added to photometric MSE loss:
  $$\mathcal{L}_i^{\text{cons}}(\theta_i) = \rho \, d_i \, \|\theta_i - m_i^k\|_2^2 + \langle p_i^k, \, \theta_i - m_i^k \rangle$$
- **Dual variable update** at each communication round (clipped to `[-10.0, 10.0]`):
  $$p_i^{k+1} = p_i^k + \rho \sum_{j \in \mathcal{N}_i} (\theta_i^k - \theta_j^k)$$

*(Note: dual sum conservation $\sum_i p_i^k = 0$ and non-IID convergence on both `ring` and `complete` graphs are verified in `tests/test_protocol_and_cadmm.py`.)*

### 3.2 Shared Initialization & Communication Graphs ($N = 4$)
- **Shared Weight Initialization (`sync_initial_weights`):** All 4 robot models are initialized with identical parameters cloned from `models[0]` before round 0 (`initial_consensus_error_l2 = 0.0`) to eliminate HashGrid/MLP feature misalignment.
- **Ring Graph (`ring`):** `4` undirected edges `[(0, 1), (1, 2), (2, 3), (0, 3)]`, degree `2` per robot.
- **Fully Connected Graph (`complete`):** `6` undirected edges (all pairs), degree `3` per robot.

### 3.3 Hyperparameters & Model Footprint

| Parameter | Value |
| :--- | :--- |
| Scene / Trajectory | Replica `office0` (`2,000` frames; global `SceneNormalization` into `[0, 1]^3`) |
| Split Mode / Eval Fraction | `periodic` / `0.20` (`1,600` train, `400` eval globally; `400` train, `100` eval per robot) |
| Global Eval Subset / Boundary $K$ | `24` shared frames (`6` per segment) / `K = 5` per side (`10` frames/boundary) |
| Epochs / Seed / Optimizer | `5` / `2137` / Adam (`lr = 0.001`) |
| Rays per Iteration / Chunk Size | `1,000` / `1,024` |
| Sampling Mode | `occupancy` (`128^3` `OccupancyGrid`, `2,097,152` cells, `10.0 MiB` per grid) |
| Model (`NGPWithHashEncoding`) | `78,848` trainable params (`315,392 B` = `0.3008 MiB`; `317,455 B` checkpoint file, `317,819 B` centralized) |
| C-ADMM Mode / $\rho$ / `sync_every` / `dual_clip` | `cadmm` / `1e-4` / `100` local steps / `10.0` |
| Shared Init | `True` (`initial_consensus_error_l2 = 0.0`) |

---

## 4. Training, Sampling, Resource & Communication Metrics

### 4.1 System & Communication Summary

| Method | Edges | Sync Rounds | Msgs Sent | Unicast Comm. (MiB / Bytes) | Broadcast-Equiv. (MiB) | Train Time (s) | Eval Time (s) | Peak VRAM (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Centralized | — | — | — | `0.00 MiB` (`0 B`) | `0.00 MiB` | `193.36` | `132.40` | `274.09` |
| Independent ($N=4$) | 0 | 0 | 0 | `0.00 MiB` (`0 B`) | `0.00 MiB` | `210.02` *(sum of 4)* | `964.85` | `304.63` *(max)* |
| **C-ADMM Ring ($N=4$)** | 4 | 19 | 152 | **`45.72 MiB`** (`47,939,584 B`) | `22.86 MiB` (`23,969,792 B`) | `212.15` | `848.21` | `312.25` |
| **C-ADMM Complete ($N=4$)** | 6 | 19 | 228 | `68.58 MiB` (`71,909,376 B`) | `22.86 MiB` (`23,969,792 B`) | `213.99` | `876.70` | `312.25` |

### 4.2 Consensus Convergence Trajectory

| Topology | Init L2 | Round 1 L2 (Peak) | Round 11 L2 (Mid) | Final L2 (Round 20) | Final Max Pairwise L2 | Final Dual Norm Mean | Mean MSE (R1 → R11 → R20) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ring** | `0.0000` | `3.3601` *(max `4.0598`)* | `1.6100` *(max `1.8678`)* | `1.5985` | `1.7690` | `0.001015` | `0.018417 → 0.003766 → 0.002586` |
| **Complete** | `0.0000` | `2.7368` *(max `3.4140`)* | `1.2215` *(max `1.2695`)* | **`1.0336`** | **`1.0851`** | `0.001231` | `0.019054 → 0.004013 → 0.003466` |

### 4.3 Per-Robot Sampling Efficiency & Final Training Loss

| Method | Robot | Final MSE Loss | Avg Samples / Ray | Sample Reduction | Final Occ. Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Centralized | global | — | `87.12` | `91.49%` | `0.2431` |
| Independent ($N=4$) | `R0` / `R1` / `R2` / `R3` | `0.001564` / `0.001120` / `0.001817` / `0.001576` | `142.45` / `132.92` / `127.34` / `125.85` | `86.09%` / `87.02%` / `87.56%` / `87.71%` | `0.3389` / `0.3233` / `0.2985` / `0.2911` |
| C-ADMM Ring ($N=4$) | `R0` / `R1` / `R2` / `R3` | `0.002456` / `0.001903` / `0.003500` / `0.002891` | `115.38` / `118.65` / `119.54` / `113.98` | `88.73%` / `88.41%` / `88.33%` / `88.87%` | `0.2635` / `0.2646` / `0.2734` / `0.2651` |
| C-ADMM Complete ($N=4$) | `R0` / `R1` / `R2` / `R3` | `0.003040` / `0.002114` / `0.004713` / `0.003802` | `124.08` / `126.29` / `132.44` / `125.63` | `87.88%` / `87.67%` / `87.07%` / `87.73%` | `0.2339` / `0.2337` / `0.2375` / `0.2313` |

*(Per-run diagnostic plots are generated under the gitignored `results/` directory: `consensus_convergence.png`, `training_loss_all_robots.png`, and `evaluation/cross_robot_matrices.png`.)*

---

## 5. Reconstruction Quality Results

### 5.1 Master Comparison Table (24 Shared Global Eval Frames, 5 Epochs)

| Method | Diagonal (Own) PSNR / SSIM / LPIPS | Off-Diag (Other) PSNR / SSIM / LPIPS | Global Avg PSNR / SSIM / LPIPS | Diag–Off PSNR Gap | Boundary Mean (60 evals) PSNR / SSIM / LPIPS | Comm. Unicast |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Centralized** | — | — | **29.79** / **0.8451** / **0.4507** | — | — | `0.00 MiB` |
| **Independent (avg robot)** | **28.92** / **0.8263** / **0.5128** | 18.76 / 0.7009 / 0.6363 | 21.30 / 0.7323 / 0.6054 | `10.16 dB` | **27.84** / 0.8377 / **0.5060** | `0.00 MiB` |
| **Independent (Oracle UB)\*** | — | — | 28.92 / 0.8263 / 0.5128 | — | 29.39 / 0.8477 / 0.4934 *(30 frames)* | `0.00 MiB` |
| **C-ADMM Ring ($N=4$)** | 26.70 / 0.8059 / 0.5692 | 24.97 / 0.7933 / 0.5787 | **25.40** / 0.7964 / **0.5763** | `1.73 dB` | 27.53 / 0.8399 / 0.5337 | **`45.72 MiB`** |
| **C-ADMM Complete ($N=4$)** | 25.75 / 0.8031 / 0.5728 | **24.99** / **0.7976** / **0.5776** | 25.18 / **0.7990** / 0.5764 | **`0.76 dB`** | 27.50 / **0.8452** / 0.5330 | `68.58 MiB` |

*\*Oracle Global is an **optimistic upper bound** that requires ground-truth images to select the better neighbouring robot on boundary frames (`1/24` boundary frame in the global eval subset); it is not autonomously achievable.*

For reference, C-ADMM Oracle Global scores (reported for completeness only) are `26.76 dB / 0.8059 / 0.5691` (Ring) and `25.76 dB / 0.8031 / 0.5722` (Complete); Boundary Oracle means (30 frames) are `28.22 dB / 0.8404 / 0.5344` (Ring) and `27.79 dB / 0.8458 / 0.5305` (Complete).

### 5.2 Full $4 \times 4$ Cross-Robot Matrices

**Independent ($N = 4$):**
- PSNR (dB):
  ```text
  [[28.59, 21.81, 18.07, 19.13],
   [19.34, 30.10, 18.26, 16.52],
   [18.49, 18.58, 27.87, 20.38],
   [19.38, 16.42, 18.68, 29.12]]
  ```
- SSIM:
  ```text
  [[0.8252, 0.7876, 0.6670, 0.7101],
   [0.7260, 0.8638, 0.6891, 0.6761],
   [0.6765, 0.7309, 0.7912, 0.6859],
   [0.7007, 0.6979, 0.6633, 0.8249]]
  ```
- LPIPS:
  ```text
  [[0.5289, 0.5985, 0.6765, 0.6223],
   [0.6126, 0.4714, 0.6599, 0.6525],
   [0.6242, 0.6176, 0.5267, 0.6149],
   [0.6226, 0.6589, 0.6744, 0.5239]]
  ```

**C-ADMM Ring ($N = 4$):**
- PSNR (dB):
  ```text
  [[27.12, 26.49, 23.27, 25.62],
   [25.13, 27.16, 24.31, 24.95],
   [24.50, 25.78, 25.34, 24.81],
   [25.94, 25.67, 23.19, 27.16]]
  ```
- SSIM:
  ```text
  [[0.8053, 0.8346, 0.7498, 0.7941],
   [0.7932, 0.8409, 0.7627, 0.7932],
   [0.7853, 0.8330, 0.7691, 0.7943],
   [0.7962, 0.8312, 0.7520, 0.8083]]
  ```
- LPIPS:
  ```text
  [[0.5489, 0.5459, 0.6147, 0.5701],
   [0.5550, 0.5440, 0.6133, 0.5694],
   [0.5770, 0.5622, 0.6155, 0.5773],
   [0.5658, 0.5682, 0.6251, 0.5682]]
  ```

**C-ADMM Complete ($N = 4$):**
- PSNR (dB):
  ```text
  [[26.04, 26.54, 23.12, 25.01],
   [24.99, 27.21, 23.44, 25.24],
   [25.16, 26.64, 23.95, 24.94],
   [25.28, 26.28, 23.17, 25.79]]
  ```
- SSIM:
  ```text
  [[0.8018, 0.8409, 0.7546, 0.7932],
   [0.7976, 0.8452, 0.7593, 0.7962],
   [0.7957, 0.8429, 0.7638, 0.7965],
   [0.7984, 0.8407, 0.7548, 0.8017]]
  ```
- LPIPS:
  ```text
  [[0.5497, 0.5436, 0.6323, 0.5735],
   [0.5597, 0.5438, 0.6266, 0.5716],
   [0.5619, 0.5500, 0.6269, 0.5738],
   [0.5572, 0.5497, 0.6317, 0.5708]]
  ```

### 5.3 Per-Robot Breakdown (Own vs. Other vs. All Segments)

| Method | Robot | Own Segment (6 frames) PSNR / SSIM / LPIPS | Other Segments (18 frames) PSNR / SSIM / LPIPS | All Segments (24 frames) PSNR / SSIM / LPIPS |
| :--- | :---: | :---: | :---: | :---: |
| Independent | `robot_0` | `28.59` / `0.8252` / `0.5289` | `19.67` / `0.7216` / `0.6325` | `21.90` / `0.7475` / `0.6066` |
| Independent | `robot_1` | `30.10` / `0.8638` / `0.4714` | `18.04` / `0.6971` / `0.6417` | `21.05` / `0.7388` / `0.5991` |
| Independent | `robot_2` | `27.87` / `0.7912` / `0.5267` | `19.15` / `0.6977` / `0.6189` | `21.33` / `0.7211` / `0.5959` |
| Independent | `robot_3` | `29.12` / `0.8249` / `0.5239` | `18.16` / `0.6873` / `0.6520` | `20.90` / `0.7217` / `0.6200` |
| C-ADMM Ring | `robot_0` | `27.12` / `0.8053` / `0.5489` | `25.13` / `0.7929` / `0.5769` | `25.63` / `0.7960` / `0.5699` |
| C-ADMM Ring | `robot_1` | `27.16` / `0.8409` / `0.5440` | `24.80` / `0.7830` / `0.5792` | `25.39` / `0.7975` / `0.5704` |
| C-ADMM Ring | `robot_2` | `25.34` / `0.7691` / `0.6155` | `25.03` / `0.8042` / `0.5722` | `25.11` / `0.7954` / `0.5830` |
| C-ADMM Ring | `robot_3` | `27.16` / `0.8083` / `0.5682` | `24.93` / `0.7931` / `0.5864` | `25.49` / `0.7969` / `0.5818` |
| C-ADMM Complete | `robot_0` | `26.04` / `0.8018` / `0.5497` | `24.89` / `0.7962` / `0.5831` | `25.18` / `0.7976` / `0.5748` |
| C-ADMM Complete | `robot_1` | `27.21` / `0.8452` / `0.5438` | `24.56` / `0.7844` / `0.5860` | `25.22` / `0.7996` / `0.5754` |
| C-ADMM Complete | `robot_2` | `23.95` / `0.7638` / `0.6269` | `25.58` / `0.8117` / `0.5619` | `25.17` / `0.7997` / `0.5781` |
| C-ADMM Complete | `robot_3` | `25.79` / `0.8017` / `0.5708` | `24.91` / `0.7979` / `0.5796` | `25.13` / `0.7989` / `0.5774` |

### 5.4 Symmetric Per-Boundary Evaluation ($K = 5$ per Side)

| Boundary (Split Frame) | Method | Left Robot PSNR (Before / After) | Right Robot PSNR (Before / After) | Pair Mean PSNR / SSIM / LPIPS | Oracle PSNR / SSIM / LPIPS |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `boundary_0_1` (`499`) | Independent | `29.25` (`30.60` / `27.91`) | `30.30` (`28.85` / `31.74`) | `29.77` / `0.8832` / `0.4557` | `31.32` / `0.8922` / `0.4395` |
| `boundary_0_1` (`499`) | C-ADMM Ring | `30.35` (`30.70` / `30.00`) | `28.15` (`28.02` / `28.29`) | `29.25` / `0.8741` / `0.4578` | `30.35` / `0.8759` / `0.4572` |
| `boundary_0_1` (`499`) | C-ADMM Complete | `30.22` (`30.59` / `29.85`) | `29.65` (`29.88` / `29.41`) | **`29.93`** / **`0.8864`** / **`0.4415`** | `30.22` / `0.8882` / `0.4355` |
| `boundary_1_2` (`999`) | Independent | `25.61` (`28.90` / **`22.32`**) | `27.77` (`26.85` / `28.68`) | `26.69` / `0.8152` / `0.4751` | `28.85` / `0.8237` / `0.4608` |
| `boundary_1_2` (`999`) | C-ADMM Ring | `25.95` (`26.33` / **`25.56`**) | `27.34` (`27.80` / `26.87`) | `26.64` / `0.8110` / `0.5228` | `27.34` / `0.8092` / `0.5319` |
| `boundary_1_2` (`999`) | C-ADMM Complete | `26.09` (`26.94` / **`25.23`**) | `26.44` (`27.26` / `25.62`) | `26.26` / `0.8131` / `0.5330` | `26.44` / `0.8125` / `0.5334` |
| `boundary_2_3` (`1499`) | Independent | `27.01` (`27.79` / `26.24`) | `27.11` (`26.03` / `28.18`) | `27.06` / `0.8148` / `0.5871` | `27.99` / `0.8272` / `0.5799` |
| `boundary_2_3` (`1499`) | C-ADMM Ring | `26.39` (`26.37` / `26.41`) | `26.98` (`26.67` / `27.30`) | `26.69` / `0.8346` / `0.6205` | `26.98` / `0.8359` / `0.6141` |
| `boundary_2_3` (`1499`) | C-ADMM Complete | `25.91` (`25.83` / `25.99`) | `26.70` (`26.41` / `27.00`) | `26.31` / **`0.8361`** / `0.6247` | `26.70` / `0.8367` / `0.6224` |

**Before-vs-After Transition Asymmetry:** Although the aggregate `boundary_mean` PSNR looks close between Independent (`27.84 dB`) and C-ADMM (`27.53 dB` Ring / `27.50 dB` Complete), Independent exhibits sharp drop-offs whenever a robot crosses into the unseen side of a boundary. Most notably, at `boundary_1_2`, `robot_1` drops by **`-6.58 dB`** (`28.90 → 22.32 dB`). C-ADMM eliminates this cliff: `robot_1` stays smooth across the handoff (`26.33 → 25.56 dB` Ring; `26.94 → 25.23 dB` Complete), lifting the unseen `after` side by **`+3.24 dB` (Ring)** and **`+2.91 dB` (Complete)**.

---

## 6. Analysis, Topology Trade-offs & Next Steps

1. **Why Ring vs. Complete differs under fixed 5 epochs:**
   - **Ring** exerts weaker global consensus coupling per round (degree 2 vs. degree 3, `L2 = 1.5985` vs. `1.0336`), leaving slightly more freedom for each robot to fit local views while saving **33.3%** unicast bandwidth (`45.72` vs. `68.58 MiB`).
   - **Complete** enforces tighter global agreement (`L2 = 1.0336`, `diag–off gap = 0.76 dB`) and improves structural consistency on boundaries (SSIM `0.8452`), slightly outperforming even Centralized's global SSIM (`0.8451`) on the boundary subset while trading off `~0.95 dB` diagonal PSNR vs. Ring.
2. **Remaining gap to Centralized (`29.79 dB`):** At 5 epochs, C-ADMM trails Centralized by `4.39 dB` (Ring) / `4.61 dB` (Complete) on global mean PSNR. Two key factors explain this:
   - **Limited Instant-NGP capacity & sampling:** Only `8` hash levels with `2^{12}` entries (`78,848` params) and single-image uniform ray sampling cause hash collisions when encoding all 4 segments jointly under consensus — directly motivating **Next Task 2** (higher capacity, multi-image / error-guided sampling, cascaded occupancy grids).
   - **Uniform parameter consensus on hash grids:** Standard C-ADMM pulls all hash-table entries equally regardless of whether a robot actually observed the corresponding spatial region (so unobserved/stale entries dilute observed ones, especially hurting `robot_2`'s harder segment `23.95–25.34 dB`) — directly motivating **Next Task 4** (**Confidence-Weighted Consensus**).

---

## 7. Reproducibility & Verification

```bash
# Local protocol & C-ADMM unit/integration tests (8 passed, 0 failed, 0 skipped)
PYTHONPATH=src pytest -v tests/test_protocol_and_cadmm.py

# Colab T4 experiments (branch: task1-cadmm-distributed)
python main.py --epochs 5
python main_independent.py --num-robots 4 --epochs 5
python main_cooperative.py --num-robots 4 --topology ring --consensus-mode cadmm --rho 1e-4 --sync-every 100 --epochs 5
python main_cooperative.py --num-robots 4 --topology complete --consensus-mode cadmm --rho 1e-4 --sync-every 100 --epochs 5
```
