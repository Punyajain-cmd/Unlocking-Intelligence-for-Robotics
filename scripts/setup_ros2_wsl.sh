#!/usr/bin/env bash
# Install / wire RoboLang ROS 2 package inside WSL Ubuntu (Humble).
# Run THIS SCRIPT FROM WSL, after Ubuntu is installed by the user.
# Do not run Windows PowerShell "wsl --install" from automation without explicit approval.
set -euo pipefail

echo "=== RoboLang ROS 2 (WSL) setup ==="
if ! grep -qi microsoft /proc/version 2>/dev/null; then
  echo "Warning: not clearly inside WSL; continuing anyway."
fi

if [ ! -f /opt/ros/humble/setup.bash ]; then
  echo "ROS 2 Humble not found. Install first, e.g.:"
  echo "  sudo apt update && sudo apt install -y ros-humble-desktop python3-colcon-common-extensions"
  echo "Then re-run this script."
  exit 2
fi

# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash

REPO_WIN="${1:-}"
if [ -z "$REPO_WIN" ]; then
  REPO_WIN="/mnt/c/Users/Advait/Downloads/Unlocking-Intelligence-for-Robotics-main/Unlocking-Intelligence-for-Robotics-main"
fi

PKG_SRC="$REPO_WIN/ros2/robolang_ros2"
if [ ! -d "$PKG_SRC" ]; then
  echo "Cannot find package at $PKG_SRC"
  echo "Pass the WSL path to the repo as argv1."
  exit 2
fi

WS="$HOME/robolang_ws"
mkdir -p "$WS/src"
ln -sfn "$PKG_SRC" "$WS/src/robolang_ros2"

cd "$WS"
rosdep update || true
rosdep install --from-paths src --ignore-src -r -y || true
colcon build --symlink-install
# shellcheck disable=SC1091
source "$WS/install/setup.bash"

echo "Built. Try:"
echo "  source $WS/install/setup.bash"
echo "  ros2 launch robolang_ros2 relay.launch.py"
echo "Or full stack: ros2 launch robolang_ros2 full_stack.launch.py"
