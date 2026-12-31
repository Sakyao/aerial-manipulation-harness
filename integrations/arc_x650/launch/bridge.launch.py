"""Start just the X650 simulation bridge, with a separate namespace."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    args = [
        DeclareLaunchArgument("namespace", default_value="x650"),
        DeclareLaunchArgument("variant", default_value="tilt", choices=["tilt", "quad"]),
        DeclareLaunchArgument("input_mode", default_value="arc", choices=["arc", "pose"]),
        DeclareLaunchArgument("publish_clock", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("require_synced_joints", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("state_port", default_value="46500"),
        DeclareLaunchArgument("reference_port", default_value="46501"),
    ]
    params = {key: ParameterValue(LaunchConfiguration(key), value_type=kind)
              for key, kind in [("input_mode", str), ("publish_clock", bool), ("variant", str),
                                ("require_synced_joints", bool),
                                ("state_port", int), ("reference_port", int)]}
    return LaunchDescription([*args, Node(package="arc_x650", executable="bridge",
                                          namespace=LaunchConfiguration("namespace"),
                                          parameters=[params], output="screen")])
