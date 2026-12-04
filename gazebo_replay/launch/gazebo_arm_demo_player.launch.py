from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    trajectory_file = LaunchConfiguration('trajectory_file')
    mapping_file = LaunchConfiguration('mapping_file')
    speed_scale = LaunchConfiguration('speed_scale')
    max_points_per_goal = LaunchConfiguration('max_points_per_goal')

    package_share = FindPackageShare('gazebo_arm_demo_player')
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('my_robot_description'),
                'launch',
                'gazebo_fr3.launch.py',
            ])
        ),
        launch_arguments={
            'gui': LaunchConfiguration('gui'),
            'demo_mapping_file': mapping_file,
            'gui_config': LaunchConfiguration('gui_config'),
            'with_control_plugin': 'true',
            'spawn_human_markers': 'false',
        }.items(),
    )

    joint_state_broadcaster = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_state_broadcaster', '--controller-manager-timeout', '30'],
        output='screen',
    )
    joint_trajectory_controller = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_trajectory_controller', '--controller-manager-timeout', '30'],
        output='screen',
    )
    player = Node(
        condition=IfCondition(LaunchConfiguration('start_player')),
        package='gazebo_arm_demo_player',
        executable='offline_arm_demo_player.py',
        parameters=[{
            'use_sim_time': False,
            'trajectory_file': trajectory_file,
            'mapping_file': mapping_file,
            'speed_scale': speed_scale,
            'max_points_per_goal': max_points_per_goal,
        }],
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument('start_player', default_value='true',
                              description='Start automatic trajectory playback.'),
        DeclareLaunchArgument('gui_config', default_value='',
                              description='Optional Gazebo GUI configuration file.'),
        DeclareLaunchArgument(
            'gui', default_value='true',
            description='Open Gazebo GUI; false runs the simulation server only.',
        ),
        DeclareLaunchArgument(
            'trajectory_file',
            default_value=PathJoinSubstitution([
                package_share, 'trajectories', 'all_actions.json'
            ]),
            description='Human-angle trajectory JSON to play.',
        ),
        DeclareLaunchArgument(
            'mapping_file',
            default_value=PathJoinSubstitution([
                package_share, 'config', 'joint_mapping.json'
            ]),
            description='FR3 initial pose and human-to-joint mapping configuration.',
        ),
        DeclareLaunchArgument(
            'speed_scale',
            default_value='1.0',
            description='Playback speed multiplier.',
        ),
        DeclareLaunchArgument(
            'max_points_per_goal',
            default_value='800',
            description='Maximum points sent in one FollowJointTrajectory goal.',
        ),
        gazebo,
        TimerAction(
            period=6.0,
            actions=[joint_state_broadcaster, joint_trajectory_controller],
        ),
        TimerAction(period=8.0, actions=[player]),
    ])
