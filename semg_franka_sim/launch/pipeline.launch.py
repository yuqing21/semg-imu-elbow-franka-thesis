from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = Path(get_package_share_directory("semg_franka_sim"))
    params = str(share / "config" / "pipeline.yaml")
    args = [
        DeclareLaunchArgument("input_file", default_value=""),
        DeclareLaunchArgument("source_mode", default_value="replay"),
        DeclareLaunchArgument("start_source", default_value="true"),
        DeclareLaunchArgument("replay_rate", default_value="1.0"),
        DeclareLaunchArgument("mapping_file", default_value=str(share / "config" / "mapping.yaml")),
        DeclareLaunchArgument("calibration_file", default_value=""),
        DeclareLaunchArgument("enable_command", default_value="false"),
        DeclareLaunchArgument("require_calibration_for_command", default_value="true"),
        DeclareLaunchArgument("require_verified_source_age", default_value="true"),
        DeclareLaunchArgument("audit_output", default_value=""),
    ]
    return LaunchDescription(args + [
        Node(
            package="semg_franka_sim", executable="semg_pipeline", name="semg_pipeline",
            output="screen", parameters=[params, {
                "use_sim_time": True,
                "mapping_file": LaunchConfiguration("mapping_file"),
                "calibration_file": LaunchConfiguration("calibration_file"),
                "enable_command": ParameterValue(LaunchConfiguration("enable_command"), value_type=bool),
                "require_calibration_for_command": ParameterValue(
                    LaunchConfiguration("require_calibration_for_command"), value_type=bool),
                "require_verified_source_age": ParameterValue(
                    LaunchConfiguration("require_verified_source_age"), value_type=bool),
                "audit_output": LaunchConfiguration("audit_output"),
            }],
        ),
        Node(
            package="semg_franka_sim", executable="semg_jsonl_source", name="semg_jsonl_source",
            condition=IfCondition(LaunchConfiguration("start_source")), output="screen",
            parameters=[params, {
                "use_sim_time": True,
                "input_file": LaunchConfiguration("input_file"),
                "source_mode": LaunchConfiguration("source_mode"),
                "replay_rate": ParameterValue(LaunchConfiguration("replay_rate"), value_type=float),
            }],
        ),
    ])
