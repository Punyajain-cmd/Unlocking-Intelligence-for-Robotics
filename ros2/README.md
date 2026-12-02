# RoboLang ROS 2 Integration

## Build (Linux, ROS 2 Humble)

```bash
cd /path/to/Unlocking-Intelligence-for-Robotics-main/ros2
colcon build --packages-select robolang_ros2
source install/setup.bash
```

## Relay only (ros2_control)

```bash
ros2 launch robolang_ros2 relay.launch.py
```

## MoveIt 2 bridge

```bash
# Terminal A — your robot MoveIt bringup
ros2 launch <your_moveit_config> demo.launch.py

# Terminal B
ros2 launch robolang_ros2 moveit_bridge.launch.py

# Terminal C — policy
cd ../..
python robot_connect.py run --robot ur5 --ros2 --command "Pick up the cup."
```

## Topic graph

```
robot_connect (EdgeRuntime)
    publishes  /robolang/joint_cmd  (sensor_msgs/JointState)
         |
         v
joint_cmd_relay  -->  /joint_trajectory_controller/joint_trajectory
moveit_bridge    -->  FollowJointTrajectory action
```

## Parameters

Edit `config/relay_params.yaml` and `config/moveit_params.yaml` for joint names matching your URDF.
