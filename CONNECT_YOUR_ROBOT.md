# Connect This Model to Any Robot (3 Steps)

Everything runs **on your machine** — no cloud required during operation.

---

## Step 1 — Pick or describe your robot

**Option A — Use a built-in arm**

```bash
python robot_connect.py list
```

Presets: `ur5`, `kuka_iiwa7`, `franka_panda`, `shadow_hand`, `simple_2dof`

**Option B — Any custom robot (YAML)**

```bash
python robot_connect.py init --name my_robot
# Edit robot_configs/my_robot.yaml (joint names, limits, gripper)
```

Only joint names, types, limits, and parent links are required. The model adapts via **robot morphology embedding** — you do not retrain for each arm.

---

## Step 2 — Choose how sensors connect

| Mode | When to use | Command flag |
|------|-------------|--------------|
| **mock** | Laptop test, no hardware | *(default)* |
| **webcam** | USB camera + language command | `--webcam` |
| **ros2** | Real robot with ROS 2 | `--ros2` |

### ROS 2 setup

1. Install ROS 2 (Humble/Jazzy) + `rclpy`, `cv_bridge`, `sensor_msgs`
2. Edit topic names in `deploy/ros2_manifest.yaml`:

```yaml
ros2:
  topics:
    camera: /camera/color/image_raw
    lidar: /scan
    tactile: /tactile/forces
    joint_states: /joint_states
    joint_cmd: /robolang/joint_cmd    # model publishes here
```

3. Run:

```bash
source /opt/ros/humble/setup.bash
python robot_connect.py run --robot ur5 --ros2 --command "Pick up the cup."
```

Your robot stack should subscribe to `/robolang/joint_cmd` **or** use the ROS 2 relay package (recommended).

### ROS 2 relay + MoveIt (recommended for real arms)

```bash
# Build once (Linux, ROS 2 Humble)
cd ros2 && colcon build --packages-select robolang_ros2 && source install/setup.bash

# Terminal A — your robot + MoveIt / ros2_control bringup
ros2 launch <your_moveit_config> demo.launch.py

# Terminal B — forward commands to trajectory controller
ros2 launch robolang_ros2 moveit_bridge.launch.py
# OR for ros2_control only:
ros2 launch robolang_ros2 relay.launch.py

# Terminal C — RoboLang policy
python robot_connect.py run --robot ur5 --ros2 --command "Pick up the cup."
```

See `ros2/README.md` for parameters and topic graph.

---

## Step 3 — Run with a language command

```bash
# Laptop demo (no robot needed)
python robot_connect.py run --robot ur5 --demo --command "Pick up the red cube."

# After champion training
python robot_connect.py run --robot ur5 \\
    --checkpoint checkpoints/champion/embodied_champion_best.pt \\
    --command "Stack the block on the platform."

# Physical Intelligence π₀ weights (optional)
python robot_connect.py run --robot ur5 --openpi /path/to/pi0_checkpoint \\
    --command "fold the towel."
```

---

## What the system outputs

Each control tick produces a `MotorCommand`:

- `joint_positions` — radians or metres per joint  
- `gripper_width` — metres (0 = closed)  
- `control_mode` — usually `"position"`

Wire this to your driver:

| Stack | How |
|-------|-----|
| **ROS 2** | Subscribe to `/robolang/joint_cmd` or use built-in publisher |
| **Python SDK** | Read `cmd.joint_positions` in your loop |
| **PLC / REST** | Small bridge script forwarding arrays |

---

## Model options

| Flag | Model |
|------|--------|
| *(default)* | `EmbodiedWAMVLA` — champion checkpoint |
| `--openpi PATH` | π₀ via [openpi](https://github.com/Physical-Intelligence/openpi) or weight mapping |
| `--checkpoint PATH` | Your trained `.pt` from `train_champion.py` |

---

## Training (before deployment)

```bash
python train_champion.py --smoke-test          # quick test
python train_champion.py --amp --epochs 40 ... # full run (GPU recommended)
```

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Slow on CPU | Use `--hz 10` and `--demo` |
| No ROS topics | Check `ros2 topic list`, edit `deploy/ros2_manifest.yaml` |
| Wrong joint count | Fix `dof` and joint list in your robot YAML |
| openpi not found | Install openpi repo or use `--checkpoint` embodied weights only |

---

## One-line summary

```bash
python robot_connect.py run --robot <preset_or_yaml> --command "<what you want>"
```

Add `--ros2` or `--webcam` when you have real sensors.


---

## Step 4 — Modular bringup (recommended on the robot PC)

```bash
python bringup.py boot --robot ur5
python bringup.py boot --robot franka_panda --capture-calib
python bringup.py run --robot ur5 --command "Pick up the red cube." --ticks 40
python bringup.py multi-smoke
```

Same VLA weights generalise across presets/YAML via morphology embedding + motion transfer. See `deploy/modularity/README.md` and `PROJECT_STATUS.md`.
