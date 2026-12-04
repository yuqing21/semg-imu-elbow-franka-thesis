from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument,IncludeLaunchDescription,TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share=Path(get_package_share_directory('semg_gazebo_realtime'))
    mapping=LaunchConfiguration('mapping_file')
    scene=IncludeLaunchDescription(PythonLaunchDescriptionSource(str(share/'launch/legacy_scene.launch.py')),
        condition=IfCondition(LaunchConfiguration('start_scene')),
        launch_arguments={'gui':LaunchConfiguration('gui'),'gui_config':LaunchConfiguration('gui_config'),
                          'demo_mapping_file':mapping,
                          'with_control_plugin':'true','spawn_human_markers':'false',
                          'world':str(share/'config/empty.world')}.items())
    spawners=[Node(package='controller_manager',executable='spawner',output='screen',
                   arguments=[name,'--controller-manager-timeout','60'])
              for name in ('joint_state_broadcaster','joint_trajectory_controller')]
    bridge=Node(package='semg_gazebo_realtime',executable='bridge',output='screen',
        condition=IfCondition(LaunchConfiguration('start_bridge')),parameters=[{
        'use_sim_time':True,'mapping_file':mapping,
        'enable_commands':ParameterValue(LaunchConfiguration('enable_commands'),value_type=bool),
        'allow_demo':ParameterValue(LaunchConfiguration('allow_demo'),value_type=bool),
        'elbow_source':LaunchConfiguration('elbow_source'),
        'experiment_mode':LaunchConfiguration('experiment_mode'),
        'allow_replay':ParameterValue(LaunchConfiguration('allow_replay'),value_type=bool),
        'max_age_s':ParameterValue(LaunchConfiguration('max_age_s'),value_type=float),
        'command_topic':LaunchConfiguration('command_topic'),
        'audit_file':LaunchConfiguration('audit_file')}])
    # Some existing scenes already publish /clock. Duplicate identical samples are harmless.
    clock=Node(package='ros_gz_bridge',executable='parameter_bridge',output='screen',
               arguments=['/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock'])
    return LaunchDescription([
        DeclareLaunchArgument('mapping_file',default_value=str(share/'config/gazebo_video_mapping.json')),
        DeclareLaunchArgument('start_scene',default_value='false'),DeclareLaunchArgument('gui',default_value='true'),
        DeclareLaunchArgument('gui_config',default_value=''),
        DeclareLaunchArgument('start_bridge',default_value='true'),
        DeclareLaunchArgument('enable_commands',default_value='false'),
        DeclareLaunchArgument('allow_demo',default_value='false'),
        DeclareLaunchArgument('elbow_source',default_value='mapped'),
        DeclareLaunchArgument('experiment_mode',default_value='shoulder_elbow'),
        DeclareLaunchArgument('allow_replay',default_value='false'),
        DeclareLaunchArgument('max_age_s',default_value='0.5'),
        DeclareLaunchArgument('command_topic',default_value='/joint_trajectory_controller/joint_trajectory'),
        DeclareLaunchArgument('audit_file',default_value=''),
        scene,TimerAction(period=6.,actions=spawners,condition=IfCondition(LaunchConfiguration('start_scene'))),clock,bridge])
