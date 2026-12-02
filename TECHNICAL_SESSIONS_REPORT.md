# Technical Sessions Report — RoboLang / Embodied WAM VLA

**Project:** Unlocking Intelligence for Robotics  
**Document type:** Engineering session log + system specification  
**Audience:** Researchers, robotics integrators, maintainers  
**Last updated:** 2026-05-19  

---

## Executive summary

Across three development sessions, the repository evolved from a **modular Vision-Language-Action (VLA) pipeline** (RoboLang) into a **deployable embodied foundation stack**:

1. **EmbodiedWAMVLA** — unified model integrating Gemini Robotics patterns (thinking VLA, motion transfer), Physical Intelligence π₀ patterns (flow matching, action chunking), and World-Action Model (WAM) research (joint world + action prediction, object-addressable slots).
2. **EdgeRuntime** — on-robot inference at 15–50 Hz with multimodal sensors, quantization, and speculative execution.
3. **Champion training** — Hugging Face mega-dataset mixing, offline RL (AWBC), and smoke-tested training loop.
4. **Integration layer** — `robot_connect.py`, ROS 2 bridge, openpi checkpoint loader, MoveIt 2 relay.

Verified on developer laptop (Windows, CPU-only): `robot_connect.py --demo` completed 50 control ticks with ~325–590 ms inference latency per step.

---

## Table of contents

1. [Session chronology](#1-session-chronology)
2. [System architecture](#2-system-architecture)
3. [Model: EmbodiedWAMVLA](#3-model-embodiedwamvla)
4. [Multimodal sensing and fusion](#4-multimodal-sensing-and-fusion)
5. [World-Action and flow heads](#5-world-action-and-flow-heads)
6. [Training systems](#6-training-systems)
7. [Deployment and latency](#7-deployment-and-latency)
8. [ROS 2 integration](#8-ros-2-integration)
9. [OpenPI checkpoint loading](#9-openpi-checkpoint-loading)
10. [Robot abstraction layer](#10-robot-abstraction-layer)
11. [File inventory](#11-file-inventory)
12. [Verification and metrics](#12-verification-and-metrics)
13. [Known limitations](#13-known-limitations)
14. [References](#14-references)

---

## 1. Session chronology

### Session A — Embodied foundation model and edge runtime

**User intent:** Integrate best practices from Gemini Robotics, π₀/openpi, WAM literature; achieve generalisation, any-robot deployment, local real-time inference, zero-sub latency multimodal sensing.

**Actions performed:**

| Work item | Deliverable |
|-----------|-------------|
| Multimodal encoders | `models/multimodal_encoder.py` — lidar, tactile, thermal, proprio, OA-WAM slots |
| WAM + flow + thinking | `models/world_action.py` |
| Unified model | `models/embodied_wam_vla.py` |
| Parallel sensors | `sensors/sensor_hub.py` |
| On-robot runtime | `deploy/edge_runtime.py`, `deploy/robot_manifest.yaml` |
| Pipeline integration | `universal_pipeline.py` defaulting to EmbodiedWAMVLA |
| Inference CLI | `inference.py --edge` |

**Design decisions:**

- **Action chunking (H=8):** Amortises inference over 8 control steps (~π₀ 50 Hz pattern); cache serves subsequent ticks in O(1).
- **FlowActionHead:** 4-step Euler integration over learned velocity field; outputs continuous actions in [-1, 1].
- **ThinkingReasoningHead:** 4 plan tokens via Transformer decoder cross-attention before action heads (Gemini Robotics “think before act”).
- **MotionTransferModule:** Shared skill-space encoder/decoder for cross-embodiment residual mapping.
- **ObjectSlotAttention:** 8 slots, 3 refinement iterations (OA-WAM).

**Bugs fixed during session:**

- `MultimodalFusion.gate` output dimension mismatch (5 vs 4 sensor gates).
- `FlowActionHead` input dimension miscalculation (513 vs 289) — fixed to `context + flat_action + time_emb(16)`.

---

### Session B — Champion training and Hugging Face data

**User intent:** Train on largest available open datasets; use RL/DL best practices; scale toward SOTA benchmarks; use laptop GPU if available.

**Actions performed:**

| Work item | Deliverable |
|-----------|-------------|
| HF streaming datasets | `data/hf_mega_dataset.py` — LeRobot repos (pusht, droid_100, bridge_orig, ALOHA sim, UR5, …) |
| Combined loss | `training/embodied_losses.py` — discrete + flow + world + chunk |
| Offline RL | `training/rl_finetune.py` — AWBC advantage weighting |
| Master trainer | `train_champion.py` — Phase 1 IL + Phase 2 RL |
| Config | `train_config_champion.yaml` |
| Training recipe | `training/training_recipe.py` — `model_type: embodied_wam` |

**HF sources configured (`CHAMPION_HF_SOURCES`):**

```
lerobot/pusht
lerobot/aloha_sim_insertion_human
lerobot/aloha_sim_transfer_cube_human
lerobot/umi_cup_in_the_wild
lerobot/droid_100
lerobot/bridge_orig
lerobot/jaco_play
lerobot/berkeley_autolab_ur5
```

**Smoke test result (CPU, Windows):**

```
Phase 1 IL:  loss 6.47 → 6.22 (2 epochs, 20 samples)
Phase 2 RL:  loss 5.30 (1 epoch)
Checkpoint:  checkpoints/champion/embodied_champion_best.pt
```

**Environment note:** `torch.cuda.is_available() == False` on target laptop; `--amp` disabled automatically.

**Bugs fixed:**

- `MetricsTracker.count` → use `_counts` dict.
- `@torch.no_grad()` on `rl_finetune_step` prevented gradients — removed decorator.
- `trust_remote_code` removed from `datasets.load_dataset` (deprecated).

---

### Session C — ROS 2, openpi, user connection UX

**User intent:** ROS2 bridge for lidar/tactile; openpi in EdgeRuntime; run on laptop; simple any-robot connection guide.

**Actions performed:**

| Work item | Deliverable |
|-----------|-------------|
| ROS 2 sensor bridge | `sensors/ros2_bridge.py` |
| ROS 2 relay package | `ros2/robolang_ros2/` — `joint_cmd_relay`, `moveit_bridge` |
| Launch files | `relay.launch.py`, `moveit_bridge.launch.py`, `full_stack.launch.py` |
| openpi loader | `models/openpi_loader.py` |
| User CLI | `robot_connect.py` |
| Guide | `CONNECT_YOUR_ROBOT.md` |

**Laptop demo result:**

```
python robot_connect.py run --robot ur5 --demo --verbose
50 ticks @ 15 Hz, infer ~326–590 ms, MotorCommand published for UR5 joints
```

**Bugs fixed:**

- Checkpoint `hidden_dim` mismatch (128 vs 256) — `infer_model_dims_from_checkpoint()`.
- Proprio dimension 7 vs 32 — padding in `MultimodalFusion`.
- Windows console `UnicodeEncodeError` on arrow character.

---

## 2. System architecture

### 2.1 End-to-end dataflow

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         SENSOR LAYER (parallel threads)                  │
│  Camera ─┐                                                                 │
│  LiDAR  ─┼─► SensorHub / ROS2SensorBridge ─► SensorReading snapshot      │
│  Tactile─┤                                                                 │
│  Thermal┤                                                                  │
│  Proprio┘                                                                  │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
┌───────────────────────────────▼─────────────────────────────────────────┐
│                         PERCEPTION (optional)                            │
│  VideoProcessor → DepthEstimator → ObjectTracker → TrajectoryEstimator    │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
┌───────────────────────────────▼─────────────────────────────────────────┐
│                    EmbodiedWAMVLA (local inference)                        │
│  TemporalBackbone + MultimodalFusion + Language + RobotMorphEmbed        │
│  ThinkingHead → CrossTransformer → WAMHead + FlowHead + DiscreteHeads    │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ MotorCommand (normalised → denormalised)
┌───────────────────────────────▼─────────────────────────────────────────┐
│                    RobotAdapter (IK, limits, gripper)                      │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
          ┌─────────────────────┼─────────────────────┐
          ▼                     ▼                     ▼
    PyBullet sim          ROS /robolang/joint_cmd    Vendor SDK
                              │
                              ▼
                    joint_cmd_relay / moveit_bridge
                              │
                              ▼
                    ros2_control / MoveIt trajectory
```

### 2.2 Component coupling

| Layer | Depends on | Produces |
|-------|------------|----------|
| `robot_connect.py` | `EdgeRuntime`, YAML manifest | User-facing loop |
| `EdgeRuntime` | `EmbodiedWAMVLA`, `SensorHub`, `RobotAdapter` | `MotorCommand` |
| `UniversalPipeline` | Same model + vision stack | `UniversalResult` |
| `train_champion.py` | `ChampionMegaDataset`, `EmbodiedChampionLoss` | `.pt` checkpoints |

---

## 3. Model: EmbodiedWAMVLA

**File:** `models/embodied_wam_vla.py`  
**Parameter count (default config):** ~13.3M @ hidden_dim=128; scales ~O(D²) with hidden_dim.

### 3.1 Forward pass (training / inference)

Given:

- `clip`: (B, T, 3, H, W) RGB tensor, T=8 default
- `flow`: (B, T, 2, H, W) optical flow (optional)
- `input_ids`, `attention_mask`: language tokens
- `joint_feats`: (B, N_joints, 9) morphology features from `RobotMorphologyEmbedding.from_robot_config`
- `sensors`: dict with optional `lidar`, `tactile`, `thermal`, `proprio` tensors

Pipeline:

1. `TemporalBackbone(clip, flow)` → `per_frame` (B, T, D), `clip_embed` (B, D)
2. `UniversalLanguageEncoder` → `lang_vec` (B, D_lang)
3. `RobotMorphologyEmbedding(joint_feats)` → `robot_vec` (B, D_robot)
4. `fusion_proj(concat)` + `MultimodalFusion` → `fused_mm`, `slots` (B, K, D)
5. `ThinkingReasoningHead` adds plan token mean to context
6. `TransformerDecoder` cross-attn: query=fused, memory=concat(per_frame, slots)
7. Heads:
   - `WorldActionHead` → `next_latent`, `action`, `action_chunk`, `idm_latent`
   - Per-DOF `action_heads` → discrete logits (B, n_dof, num_bins)
   - `gripper_head` → (B, num_bins)

### 3.2 Inference modes

| Mode | Mechanism | Latency characteristic |
|------|-----------|------------------------|
| Flow + chunk cache | `action_chunk` (B, H, dof); index 0..H-1 without re-forward | ~0 ms on cache hits |
| Flow single | `action` vector from WAM head | Full forward pass |
| Discrete fallback | argmax per-DOF bin | Compatible with legacy checkpoints |

### 3.3 Cross-embodiment

`MotionTransferModule.transfer(action, source_dof, target_dof)` maps normalised actions between DOF counts via 128-D skill space.

`RobotMorphologyEmbedding` encodes per-joint: type one-hot (3), axis (3), normalised limits (2), normalised max velocity (1) = 9 features/joint.

---

## 4. Multimodal sensing and fusion

**Files:** `sensors/sensor_hub.py`, `sensors/ros2_bridge.py`, `models/multimodal_encoder.py`

### 4.1 SensorHub threading model

Each modality runs `poll_loop` in a daemon thread at `target_fps` (default 30 Hz). Ring buffer depth = 4. `snapshot()` is non-blocking — reads latest tuple per modality.

Modes:

| `mode` | Behaviour |
|--------|-----------|
| `mock` | Synthetic random tensors for dev |
| `live` | OpenCV webcam + mock proprio |
| `ros2` | `ROS2SensorBridge` subscriptions |

### 4.2 Encoder specifications

| Modality | Input shape | Encoder output |
|----------|-------------|----------------|
| Camera | via TemporalBackbone | D |
| LiDAR | (B, 1, H, W) BEV | 128 |
| Tactile | (B, C) or (B, C, H, W) | 64 |
| Thermal | (B, 1, H, W) | 64 |
| Proprio | (B, state_dim) padded to 32 | 128 |

`MultimodalFusion` concatenates [vis, lidar, tactile, thermal, proprio], applies learned gate (4-D) × presence mask, projects to D, runs `ObjectSlotAttention` (K=8 slots).

### 4.3 ROS 2 topic bindings (default)

```yaml
camera: /camera/color/image_raw
lidar: /scan
tactile: /tactile/forces
thermal: /thermal/image
joint_states: /joint_states
joint_cmd: /robolang/joint_cmd
```

---

## 5. World-Action and flow heads

**File:** `models/world_action.py`

### 5.1 WorldActionHead — joint p(o', a | o, l)

```
next_latent = MLP(context)           # world prediction branch
action      = tanh(Linear(context)) # immediate action
action_chunk = FlowActionHead.sample(context)  # H-step horizon
idm_latent  = MLP(concat(context, action))     # inverse dynamics auxiliary
```

Loss (`compute_loss`):

```
L = L_action + 0.3 * L_world + 0.2 * L_chunk
```

### 5.2 FlowActionHead — π₀-style

State: `a ∈ R^{H × max_dof}` initialised Gaussian.  
For t = 0..3:

```
inp = [context, flatten(a), time_emb(t)]
v = MLP(inp)
a ← a + v / 4
return tanh(a)
```

### 5.3 ThinkingReasoningHead

Learned queries Q ∈ R^{4×D}. `TransformerDecoder(Q, visual_memory)` → plan tokens; mean pooled into context residual.

---

## 6. Training systems

### 6.1 `train_universal.py`

Original trainer; supports `UniversalVLAModel` and synthetic/openx/bridge datasets.

### 6.2 `train_champion.py`

**Phase 1 — Imitation learning**

- Optimiser: AdamW, param groups (backbone 0.1× LR)
- Scheduler: WarmupCosine
- Loss: `EmbodiedChampionLoss` (discrete CE + flow MSE + world MSE + chunk MSE)
- EMA: decay 0.999

**Phase 2 — Offline RL (AWBC)**

- Advantage: `exp(-||a - â||²)` from detached prediction
- Weighted total loss; LR × 0.25

### 6.3 Dataset: ChampionMegaDataset

Composition:

```
n_synthetic = n_episodes * synthetic_ratio   (default 35%)
n_hf        = n_episodes - n_synthetic
per HF repo: min(max_per_hf, n_hf / |sources|) * weight
```

Streaming via `datasets.load_dataset(..., streaming=True)`.

### 6.4 Recommended production training command

```bash
python train_champion.py \
  --amp --pretrained \
  --epochs 40 --rl-epochs 8 \
  --batch 16 --n-episodes 50000 --max-per-hf 5000 \
  --hidden-dim 512 --num-layers 6
```

**Hardware:** NVIDIA GPU ≥8 GB VRAM; 16+ GB recommended for batch 16 @ 512-D.

---

## 7. Deployment and latency

**File:** `deploy/edge_runtime.py`

### 7.1 Control loop

```python
while running:
    snap = sensor_hub.snapshot()
    cmd = runtime.step()  # call at control_hz
    send_to_actuators(cmd)
```

`step()` logic:

1. Append camera frame to deque (maxlen=clip_len)
2. If buffer full and `step_count % inference_every == 0`: run `_infer`
3. Else return `_last_cmd` (speculative execution)
4. If ROS2: `publish_motor_command(cmd)`

### 7.2 Latency optimizations (`models/latency_optimizer.py`)

| Technique | Effect |
|-----------|--------|
| `InferenceCache` | Hash(clip↓sample + command) → cached (action, gripper) |
| `FrameFeatureCache` | Reuse per-frame CNN features in sliding window |
| `quantize_dynamic` | INT8 GRU/LSTM on CPU |
| `quantize_fp16` | Half precision on CUDA |
| `warmup_model` | JIT / allocator warm-up |
| Action chunk cache | 7/8 ticks skip forward pass |

### 7.3 Measured laptop performance (Session C)

| Metric | Value |
|--------|-------|
| Device | CPU (no CUDA) |
| Control rate | 15 Hz (--demo) |
| Inference latency | 326–776 ms (p50 ~450 ms) |
| Buffer | 8/8 frames |
| Model | EmbodiedWAMVLA + champion checkpoint (hidden_dim=128) |

---

## 8. ROS 2 integration

**Package:** `ros2/robolang_ros2` (ament_python)

### 8.1 Nodes

| Node | Executable | Role |
|------|------------|------|
| `joint_cmd_relay` | `joint_cmd_relay.py` | `JointState` → `JointTrajectory` or `Float64MultiArray` |
| `moveit_bridge` | `moveit_bridge.py` | `JointState` → `FollowJointTrajectory` action |

### 8.2 Topic graph

```
robot_connect / EdgeRuntime
    PUB  /robolang/joint_cmd                    sensor_msgs/JointState

joint_cmd_relay
    SUB  /robolang/joint_cmd
    PUB  /joint_trajectory_controller/joint_trajectory

moveit_bridge
    SUB  /robolang/joint_cmd
    ACT  /joint_trajectory_controller/follow_joint_trajectory
```

### 8.3 Build and launch

```bash
cd ros2 && colcon build --packages-select robolang_ros2
source install/setup.bash
ros2 launch robolang_ros2 moveit_bridge.launch.py
```

Parameters: `config/relay_params.yaml`, `config/moveit_params.yaml` — **must match URDF joint names**.

---

## 9. OpenPI checkpoint loading

**File:** `models/openpi_loader.py`

Resolution order:

1. **Native openpi** — `policy_config.create_trained_policy(cfg, checkpoint_dir)` if package installed
2. **Safetensors / PyTorch** — `load_file` → partial `state_dict` map into `EmbodiedWAMVLA`
3. **Hugging Face** — `hf_hub_download(repo_id, "model.safetensors")`
4. **Fallback** — `embodied_champion_best.pt`

`OpenPIPolicyWrapper.predict()` adapts VLA call signature: decodes clip tensor → uint8 frames, runs openpi `policy.infer(obs)`.

EdgeRuntime activation: `model_type="openpi"` or `--openpi PATH` in `robot_connect.py`.

---

## 10. Robot abstraction layer

### 10.1 Configuration schema

**File:** `robot/robot_config.py`

`RobotConfig` fields: `name`, `dof`, `control_mode`, `joints[]`, `end_effectors[]`, `gripper_joints[]`.

Load paths:

- Preset keys: `ur5`, `kuka_iiwa7`, `franka_panda`, `shadow_hand`, `simple_2dof`
- YAML path: `robot_configs/my_robot.yaml`

### 10.2 MotorCommand

```python
@dataclass
class MotorCommand:
    joint_positions:  np.ndarray   # radians or metres
    joint_velocities: Optional[np.ndarray]
    gripper_width:    float        # metres
    control_mode:     str          # position | velocity | torque
```

### 10.3 User entry point

```bash
python robot_connect.py run --robot <preset|yaml> --command "<task>"
```

Flags: `--webcam`, `--ros2`, `--checkpoint`, `--openpi`, `--demo`, `--hz`.

---

## 11. File inventory

### 11.1 New files (Sessions A–C)

```
models/
  embodied_wam_vla.py      # Unified embodied policy
  multimodal_encoder.py    # Sensor fusion + OA-WAM slots
  world_action.py          # WAM, flow, thinking, motion transfer
  openpi_loader.py         # π₀ / openpi integration

sensors/
  sensor_hub.py            # Parallel multimodal acquisition
  ros2_bridge.py           # ROS 2 subscriptions

deploy/
  edge_runtime.py          # On-robot control loop
  robot_manifest.yaml
  ros2_manifest.yaml

data/
  hf_mega_dataset.py       # HF LeRobot streaming + synthetic mix

training/
  embodied_losses.py
  rl_finetune.py

train_champion.py
train_config_champion.yaml

robot_connect.py
CONNECT_YOUR_ROBOT.md
TECHNICAL_SESSIONS_REPORT.md   # this document

ros2/robolang_ros2/
  robolang_ros2/joint_cmd_relay.py
  robolang_ros2/moveit_bridge.py
  launch/*.launch.py
  config/*.yaml
```

### 11.2 Modified core files

```
universal_pipeline.py    # use_embodied_wam=True default
inference.py               # --edge mode
training/training_recipe.py
data/openx_loader.py     # champion dataset type
README.md
requirements.txt
```

### 11.3 Checkpoints produced

```
checkpoints/champion/best_model.pt
checkpoints/champion/embodied_champion_best.pt
```

---

## 12. Verification and metrics

### 12.1 Tests executed

| Command | Result |
|---------|--------|
| `EmbodiedWAMVLA` init | 13.3M params @ hidden=128 |
| `train_champion.py --smoke-test` | Exit 0; checkpoints saved |
| `inference.py --edge --n-ticks 5` | Exit 0 (post fixes) |
| `robot_connect.py run --demo` | Exit 0; 50 ticks; joint commands logged |

### 12.2 KPI targets (project README)

| Metric | Target | Status |
|--------|--------|--------|
| TSR | 80–85% | Requires full training + eval harness |
| GCA | 90% | Not benchmarked this session |
| Control latency | <20 ms @ 50 Hz GPU | CPU ~450 ms; GPU not available on dev laptop |
| Multi-robot | 1 model, N YAMLs | Architecture supported; validated presets |

---

## 13. Known limitations

> **2026-09-24 package note:** modular bringup, laptop champion ckpt, sim2real adapt, joint clamp/workspace fixes, `scripts/verify_package.py`, and WSL ROS helpers are in-tree. Items below remain open for production quality.



1. **No CUDA on dev laptop** — full champion training and FP16 edge inference not validated locally.
2. **HF streaming** — smoke test pulled only 1 clip per repo (low `max_per_hf`); full 50k run needed for quality.
3. **openpi native** — requires separate `openpi` install + GPU; weight mapping is partial/heuristic.
4. **Gemini Robotics** — not open weights; patterns reimplemented, not distilled from Google models.
5. **Internet video pretrain** — not implemented (Ego4D / SSv2 Phase 0).
6. **ROS 2 on Windows** — package targets Linux/Humble; sensor bridge from Python works cross-platform with rclpy if installed.
7. **Safety** — no explicit collision checking in policy loop; integrate MoveIt planning scene for production.
8. **package.xml** — verify `<name>` tag renders correctly in your XML editor (ROS standard tag).

---

## 14. References

| System | Source |
|--------|--------|
| Gemini Robotics | [DeepMind blog](https://deepmind.google/discover/blog/gemini-robotics-brings-ai-into-the-physical-world/), arXiv:2503.20020 |
| π₀ / openpi | [Physical Intelligence](https://github.com/Physical-Intelligence/openpi), arXiv:2410.24164 |
| WAM survey | [Awesome WAM](https://openmoss.github.io/Awesome-WAM/) |
| OA-WAM | arXiv:2605.06481 |
| OpenVLA | arXiv:2406.09246 |
| RT-2 | arXiv:2307.15818 |
| LeRobot datasets | [Hugging Face lerobot](https://huggingface.co/lerobot) |
| Open X-Embodiment | robotics-transformer-x.github.io |

---

## Appendix A — Default hyperparameters

```yaml
# EmbodiedWAMVLA (edge default after champion smoke)
hidden_dim: 128
num_bins: 64
num_heads: 4
num_layers: 2
action_horizon: 8
num_object_slots: 8
clip_len: 8
img_size: 224
control_hz: 50  # 15 in --demo on CPU

# Champion training (production target)
hidden_dim: 512
num_bins: 256
num_layers: 6
epochs: 40
rl_epochs: 8
n_episodes: 50000
```

## Appendix B — Command reference

```bash
# User
python robot_connect.py list
python robot_connect.py init --name my_robot
python robot_connect.py run --robot ur5 --ros2 --command "..."

# Train
python train_champion.py --smoke-test
python train_champion.py --amp --epochs 40 --n-episodes 50000

# ROS 2
cd ros2 && colcon build --packages-select robolang_ros2
ros2 launch robolang_ros2 moveit_bridge.launch.py
```

---

*End of technical sessions report.*
