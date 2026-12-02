# Modular multi-robot deployment

Goal: one stack on the **robot computer** that:

1. **Discovers** morphology, sensors, compute, checkpoints  
2. **Analyzes** a deployment plan (mode / Hz / quant / risks)  
3. **Calibrates** itself (workspace frames + sim2real TTA)  
4. **Controls** — language → decide → plan → act, generalising across arms via morphology embedding + motion transfer  

## Quick start

```powershell
python bringup.py multi-smoke
python bringup.py boot --robot ur5
python bringup.py run --robot franka_panda --command "Pick up the red cube." --ticks 30 --verbose
```

Same checkpoint, different `--robot` / YAML. Add a new arm with `python robot_connect.py init --name my_arm` then `python bringup.py boot --robot robot_configs/my_arm.yaml`.

Reports written to `deploy/last_*.json`.


## Verify & tests

```powershell
python scripts/verify_package.py
python -m pytest tests/test_modularity.py -q
powershell -ExecutionPolicy Bypass -File scripts/smoke_package.ps1
```

## Discovery notes

- Webcam probe is optional; default analyze path prefers **mock** unless ROS 2 is available.
- When ROS 2 + `rclpy` are up, discovery best-effort probes `/joint_states` for live joint names/positions.
- Living project status: `../../PROJECT_STATUS.md`
