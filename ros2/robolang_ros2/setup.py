from setuptools import setup

package_name = "robolang_ros2"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", [
            "launch/relay.launch.py",
            "launch/moveit_bridge.launch.py",
            "launch/full_stack.launch.py",
        ]),
        ("share/" + package_name + "/config", [
            "config/relay_params.yaml",
            "config/moveit_params.yaml",
        ]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="RoboLang",
    maintainer_email="user@example.com",
    description="RoboLang ROS 2 relay and MoveIt bridge",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "joint_cmd_relay = robolang_ros2.joint_cmd_relay:main",
            "moveit_bridge = robolang_ros2.moveit_bridge:main",
        ],
    },
)
