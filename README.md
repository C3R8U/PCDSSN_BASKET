# PCDSSN: Pose-guided Counterfactual Dual-stream State Space Network

PCDSSN estimates fine-grained basketball skills from player highlight videos. The network combines pose-guided state transitions, dual-stream visual and skill recurrence, visual-state mean-shift intervention, and skill-conditioned memory aggregation. Each video receives an ordinal prediction for 20 skills, with five levels per skill.

## Dataset and input preparation

Dataset: [BASKET](https://huggingface.co/datasets/yulupan/BASKET).

The data loader reads video paths, player identities, league identifiers and skill annotations. The protocol separates players across training, validation and test partitions. Evaluation covers in-domain, unseen-season, unseen-league and joint unseen-season/unseen-league settings. Target leagues are reserved for testing. The held-out league identifiers are 43, 71, 115 and 229; the held-out season is 17-18.

| Setting | Value |
|---|---|
| Sampling intervals per video | 32 |
| Frames per clip | 32 |
| Sampling rate | 8 fps |
| Total sampled frames | 1,024 |
| Visual input resolution | 224 × 224 |
| Shot-boundary comparison resolution | 32 × 32 |
| Normalized pixel difference threshold | 0.20 |
| Pose estimator | AlphaPose FastPose, ResNet-50 |
| Pose input resolution | 256 × 192 |
| Body joints | 17 |
| Joint confidence threshold | 0.30 |
| Tracking | PoseFlow |
| Appearance encoder | OSNet x1.0, Market1501 weights |
| Track cosine similarity threshold | 0.65 |
| Minimum matched clips | 3 |
| Visual backbone | VideoMamba-M, Kinetics-400 weights |
| Frozen backbone blocks | 1–31 |
| Spatial feature map | 14 × 14 × 576 |

Clips are sampled around the centers of equally spaced intervals. Shot boundaries restrict each clip to the continuous shot containing its center. Boundary padding is excluded by a validity mask. Track embeddings are averaged and normalized for identity matching. Videos with fewer than three matched clips use full-frame visual features and zero pose input. Player features are pooled over the target bounding box; background features are pooled outside detected human regions. Empty regions use full-frame means.

## Model architecture

### Pose encoding

For each frame, the 136 unordered joint pairs provide normalized relative coordinates, frame-to-frame displacement and pair validity. Coordinates are normalized by bounding-box height, clamped to at least one. The first displacement in each clip is zero. The resulting 680-dimensional vector is mapped to a 64-dimensional pose embedding through a linear layer and tanh activation.

### Dynamic state transition

The skill state has dimension D = 64 and low-rank factor width r = 4. Two pose-conditioned linear mappings generate U and V of shape 64 × 4. The continuous transition uses skew-symmetric coupling and positive diagonal dissipation:

```text
K_t = (U_t V_t^T - V_t U_t^T) / sqrt(r)
D_t = diag(0.05 + sigmoid(W_d p_t + b_d))
A_t = K_t - D_t
z_t = concat(x_t, p_t)
delta_t = 0.05 + 0.45 * sigmoid(w_delta^T z_t + b_delta)
u_t = sigmoid(W_b z_t) * tanh(W_u z_t)
(I - delta_t A_t) h_candidate = h_previous + delta_t u_t
```

The concatenated input has 640 dimensions. The time step is bounded between 0.05 and 0.50, and the dissipation lower bound is 0.05. Backward Euler integration uses a linear solve rather than explicit matrix inversion. With identical external inputs and visual states, the projected update has a contraction bound of 1 / (1 + 0.05 × 0.05).

### Dual-stream recurrence and visual-state intervention

The visual stream maps 576-dimensional background features into a 64-dimensional state using a learnable sigmoid gate. Both streams start from zero for each clip.

```text
rho = sigmoid(b_v)
v_t = rho * v_previous + (1 - rho) * tanh(W_v g_t)
h_t = h_candidate - v_t * (v_t^T h_candidate) / (v_t^T v_t)
```

Projection is bypassed when the visual-state norm is at most 1e-6. The projected skill state feeds the next recurrence step. A 17-class source-league head supervises the mean visual state over valid positions during training.

For intervention, another sample from a different source league supplies a visual-state mean. Every valid position in the original sample receives the same detached offset:

```text
v_shifted = v + lambda * stop_gradient(mean_v_other - mean_v)
lambda = 0.50
```

Player and pose inputs remain unchanged. The skill recurrence is evaluated again using the shifted visual states. The consistency loss is the squared trajectory difference divided by the detached reference trajectory energy plus 1e-6. The reference trajectory is detached. Intervention and league classification are disabled during evaluation; visual recurrence and projection remain active.

### Skill-conditioned memory and ordinal prediction

Forward and backward recurrences share parameters and independently initialize their states. Reverse-direction joint displacements are recomputed. Aligned 64-dimensional states are concatenated, averaged over valid frames and mapped from 128 to 64 dimensions to form clip memories. Each skill has a learnable 64-dimensional query. Scaled dot-product scores (scale = sqrt(64)) determine softmax weights over valid clips.

Each skill has a scalar scoring head and four ordered thresholds. Positive threshold increments are generated with softplus. Cumulative sigmoid probabilities are converted into five level probabilities, and the highest-probability level is selected. Defensive consistency is encoded as `4 - y` internally and restored to the original label convention at output.

## Training configuration

| Parameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 0.0003 |
| Weight decay | 0.01 |
| Epochs | 30 |
| Batch size | 8 |
| Batch composition | 2 source leagues, 4 videos per league |
| Linear weight initialization | Xavier uniform |
| Bias initialization | Zero |
| Gradient norm limit | 1.0 |
| League classification loss weight | 0.10 |
| Trajectory consistency loss weight | 0.50 |
| Random seeds | 42, 123, 2024, 3407, 2026 |
| Checkpoint selection | Highest mean skill accuracy on source validation set |

The objective is ordinal binary cross-entropy plus 0.10 times the league classification loss and 0.50 times the trajectory consistency loss. Direction-specific auxiliary losses are averaged. Pose, appearance and backbone feature extraction use frozen networks. Training uses CUDA when available. The timing utility specifies an NVIDIA A100 80 GB, FP16 autocast, 20 warm-up iterations and 100 measured iterations, with batch sizes of eight for training and one for inference.

## Setup and execution

Install the dependencies and configure the external model repositories and pretrained weights listed in `requirements.txt` and `environment.example`. Authenticate with Hugging Face using an account authorized to access BASKET.

```bash
python -m pip install -r requirements.txt
hf auth login
# Set local paths in environment.example before sourcing it.
source environment.example
bash run.sh download
bash run.sh audit
bash run.sh extract
python tests.py
bash run.sh main
bash run.sh grid
bash run.sh sensitivity
```

The annotation reader supports a `columns.json` mapping from internal skill names to dataset column names and a `players.csv` manifest with `path,player,split` columns. The split audit checks player isolation, holdout membership and partition sizes before training. Feature caches are stored separately from the dataset. Training creates per-seed configuration records, JSONL logs, validation-selected checkpoints and aligned prediction files under `RUN_ROOT`.

## Experiment configuration

| Variant | Setting |
|---|---|
| `full` | Complete PCDSSN |
| `no_pose` | Zero pose embedding |
| `no_coupling` | Remove skew-symmetric coupling |
| `no_shift` | Disable visual-state intervention |
| `no_both` | Disable intervention and projection |
| `equal` | Uniform clip aggregation |
| `categorical` | Independent five-class prediction heads |

Projection is assessed conditionally by comparing `no_shift` with `no_both`. The parameter grid covers ranks 1, 2, 3, 4, 6 and 8 and intervention strengths 0, 0.25, 0.50, 0.75 and 1.00. Identity matching thresholds range from 0.55 to 0.75 in increments of 0.05. Clip-count experiments use 4 to 32 clips in increments of four. Sensitivity analysis varies missing-pose proportions from 0 to 0.50 and removes high-weight, low-weight or randomly selected clips.

Evaluation computes exact accuracy, mean absolute error, within-one-level accuracy, quadratic weighted kappa, per-skill and pooled 5 × 5 confusion matrices, majority-class baselines and in-domain/cross-league accuracy gaps. Five-seed summaries use sample standard deviations. Paired comparisons align video predictions and use 10,000 player-cluster bootstrap draws, 95% confidence intervals and Holm adjustment across eight comparisons. The comparison command reads aligned external VideoMamba and Uni-FineParser predictions from their named run directories. Linear probes estimate source-league information in frozen skill states.

## File descriptions

| File | Purpose |
|---|---|
| `data.py` | Downloads BASKET, indexes annotations, validates player-level splits and builds balanced training batches. |
| `extract.py` | Samples clips, tracks players and caches frozen visual features and joint coordinates. |
| `model.py` | Defines pose encoding, the backward Euler solver, dual-stream recurrence, intervention, memory aggregation and ordinal heads. |
| `train.py` | Trains model variants across fixed seeds, records logs, selects checkpoints and evaluates predictions. |
| `statistics_aqa.py` | Calculates ordinal metrics, confusion matrices, seed summaries and paired bootstrap statistics. |
| `analysis.py` | Compares aligned prediction runs and evaluates missing poses and clip removal. |
| `audit.py` | Summarizes tracking outcomes and prepares stratified identity-review records. |
| `benchmark.py` | Provides parameter counting, timing and linear-solver operation estimates. |
| `tests.py` | Checks model gradients, mean-shift behavior, contraction and ordinal metric calculations using temporary tensors. |
| `run.sh` | Dispatches data preparation, training and experiment commands. |
| `environment.example` | Defines local paths for datasets, feature caches, run directories and pretrained models. |
| `requirements.txt` | Lists Python dependencies and external model repositories. |
