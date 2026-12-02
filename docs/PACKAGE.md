# RoboLang package layout

See also the living [PROJECT_STATUS.md](../PROJECT_STATUS.md).

## Entrypoints

| Command | Purpose |
|---------|---------|
| `python scripts/verify_package.py` | Imports, presets, checkpoints, modularity, docs |
| `python bringup.py multi-smoke` | Discover+analyze all presets |
| `python bringup.py boot --robot <name>` | Full bringup (mock sensors OK) |
| `python bringup.py run --robot <name> --command "..."` | Bringup + control ticks |
| `python demo.py` / `inference.py` | Classic + universal VLA demos |
| `python train_champion.py --laptop` | CPU-friendly champion fine-tune |
| `scripts/setup_ros2_wsl.ps1` | After *you* install WSL Ubuntu, build ROS package |

## Modules

- `deploy/modularity/` — discovery, analysis, calibration, ModularBringup
- `robot/` + `robot_configs/` — morphology + YAML presets
- `models/` + `universal_pipeline.py` — Embodied WAM VLA
- `sim2real/` — TTA / adaptation
- `ros2/robolang_ros2/` — Humble package (joint relay, MoveIt bridge stubs)
- `integrations/` — sibling Computer Vision / gesture NLP bridges
