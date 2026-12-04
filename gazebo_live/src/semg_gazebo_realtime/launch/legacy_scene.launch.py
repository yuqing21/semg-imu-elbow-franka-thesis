import os
import json
import xml.etree.ElementTree as ET

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_fr3_urdf(context):
    with_control_plugin = LaunchConfiguration('with_control_plugin').perform(context)
    urdf_file = LaunchConfiguration('urdf_file').perform(context)

    franka_description_share = get_package_share_directory('franka_description')
    xacro_file = os.path.join(franka_description_share, 'robots', 'fr3', 'fr3.urdf.xacro')

    robot_doc = xacro.process_file(
        xacro_file,
        mappings={
            'hand': 'true',
            'gazebo': with_control_plugin,
            'ros2_control': with_control_plugin,
            'use_fake_hardware': 'false',
        },
    )

    os.makedirs(os.path.dirname(urdf_file), exist_ok=True)
    robot_xml = robot_doc.toxml().replace(
        'package://franka_description',
        f'file://{franka_description_share}',
    )
    robot_xml = add_world_fixed_joint(robot_xml)
    demo_mapping_file = LaunchConfiguration('demo_mapping_file').perform(context)
    if demo_mapping_file:
        with open(demo_mapping_file, encoding='utf-8') as stream:
            mapping = json.load(stream)
        if not mapping.get('simulation_only'):
            raise ValueError('demo_mapping_file must be simulation_only')
        root = ET.fromstring(robot_xml)
        for name, home, lower, upper in zip(
            mapping['robot_joint_names'], mapping['robot_home_positions_rad'],
            mapping['robot_joint_min_rad'], mapping['robot_joint_max_rad'],
        ):
            joint = root.find(f"./joint[@name='{name}']")
            joint.find('limit').set('lower', str(lower))
            joint.find('limit').set('upper', str(upper))
            safety = joint.find('safety_controller')
            if safety is not None:
                safety.set('soft_lower_limit', str(lower))
                safety.set('soft_upper_limit', str(upper))
            initial = root.find(
                f"./ros2_control/joint[@name='{name}']/state_interface[@name='position']/param[@name='initial_value']"
            )
            if initial is not None:
                initial.text = str(home)
        robot_xml = ET.tostring(root, encoding='unicode')

    with open(urdf_file, 'w', encoding='utf-8') as file:
        file.write(robot_xml)

    return []


def add_world_fixed_joint(robot_xml):
    root = ET.fromstring(robot_xml)
    if root.find("./link[@name='world']") is None:
        ET.SubElement(root, 'link', {'name': 'world'})
    joint = root.find("./joint[@name='world_joint']")
    if joint is None:
        joint = ET.SubElement(root, 'joint', {'name': 'world_joint', 'type': 'fixed'})
        ET.SubElement(joint, 'parent', {'link': 'world'})
        ET.SubElement(joint, 'child', {'link': 'base'})
    origin = joint.find('origin')
    if origin is None:
        origin = ET.SubElement(joint, 'origin')
    origin.set('xyz', '0.15 0 1.8')
    origin.set('rpy', '0 1.5707963267948966 0')
    return ET.tostring(root, encoding='unicode')


def generate_launch_description():
    use_sim = LaunchConfiguration('use_sim')
    start_gazebo = LaunchConfiguration('start_gazebo')
    world = LaunchConfiguration('world')
    world_name = LaunchConfiguration('world_name')
    with_control_plugin = LaunchConfiguration('with_control_plugin')
    urdf_file = LaunchConfiguration('urdf_file')
    spawn_human_markers = LaunchConfiguration('spawn_human_markers')
    human_marker_x = LaunchConfiguration('human_marker_x')
    human_marker_y = LaunchConfiguration('human_marker_y')
    human_marker_z = LaunchConfiguration('human_marker_z')
    human_marker_spacing = LaunchConfiguration('human_marker_spacing')

    robot_description_content = ParameterValue(
        Command(['cat ', urdf_file]), value_type=str,
    )

    gz_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('ros_gz_sim'),
                'launch',
                'gz_sim.launch.py',
            ])
        ]),
        condition=IfCondition(start_gazebo),
        launch_arguments={'gz_args': [
            PythonExpression(["'-r ' if '", LaunchConfiguration('gui'), "' == 'true' else '-r -s '"]),
            world,
            PythonExpression([
                "' --gui-config ' + '", LaunchConfiguration('gui_config'),
                "' if '", LaunchConfiguration('gui_config'), "' else ''",
            ]),
        ]}.items(),
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description_content,
            'use_sim_time': use_sim,
        }],
    )

    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-name',
            'fr3',
            '-file',
            urdf_file,
            '-x',
            '0',
            '-y',
            '0',
            '-z',
            '0',
            '-allow_renaming',
            'false',
        ],
        output='screen',
    )

    gazebo_set_pose_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            ['/world/', world_name, '/set_pose@ros_gz_interfaces/srv/SetEntityPose'],
        ],
        output='screen',
    )

    spawn_wrist_marker = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-name',
            'human_wrist_marker',
            '-file',
            PathJoinSubstitution([
                FindPackageShare('my_robot_description'),
                'models',
                'human_wrist_marker',
                'model.sdf',
            ]),
            '-x',
            human_marker_x,
            '-y',
            human_marker_y,
            '-z',
            human_marker_z,
            '-allow_renaming',
            'false',
        ],
        condition=IfCondition(spawn_human_markers),
        output='screen',
    )

    spawn_elbow_marker = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-name',
            'human_elbow_marker',
            '-file',
            PathJoinSubstitution([
                FindPackageShare('my_robot_description'),
                'models',
                'human_elbow_marker',
                'model.sdf',
            ]),
            '-x',
            PythonExpression([human_marker_x, ' + ', human_marker_spacing]),
            '-y',
            human_marker_y,
            '-z',
            human_marker_z,
            '-allow_renaming',
            'false',
        ],
        condition=IfCondition(spawn_human_markers),
        output='screen',
    )

    spawn_shoulder_marker = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-name',
            'human_shoulder_marker',
            '-file',
            PathJoinSubstitution([
                FindPackageShare('my_robot_description'),
                'models',
                'human_shoulder_marker',
                'model.sdf',
            ]),
            '-x',
            PythonExpression([human_marker_x, ' + 2.0 * ', human_marker_spacing]),
            '-y',
            human_marker_y,
            '-z',
            human_marker_z,
            '-allow_renaming',
            'false',
        ],
        condition=IfCondition(spawn_human_markers),
        output='screen',
    )

    cleanup_existing_models = [
        ExecuteProcess(
            cmd=[
                'ign',
                'service',
                '-s',
                ['/world/', world_name, '/remove'],
                '--reqtype',
                'ignition.msgs.Entity',
                '--reptype',
                'ignition.msgs.Boolean',
                '--timeout',
                '1000',
                '--req',
                f'name: "{model_name}" type: MODEL',
            ],
            output='log',
        )
        for model_name in (
            'fr3',
            'fr3_0',
            'fr3_1',
            'fr3_2',
            'human_arm_markers',
            'human_shoulder_marker',
            'human_elbow_marker',
            'human_wrist_marker',
        )
    ]

    return LaunchDescription([
        DeclareLaunchArgument('use_sim', default_value='true'),
        DeclareLaunchArgument('start_gazebo', default_value='true'),
        DeclareLaunchArgument('demo_mapping_file', default_value='',
                              description='Simulation-only joint limits and spawn pose for the demo.'),
        DeclareLaunchArgument('gui_config', default_value='',
                              description='Optional Gazebo GUI configuration file.'),
        DeclareLaunchArgument('gui', default_value='true',
                              description='Open Gazebo GUI; false runs the simulation server only.'),
        DeclareLaunchArgument(
            'with_control_plugin',
            default_value='false',
            description='Load franka_ign_ros2_control in the spawned Gazebo model.',
        ),
        DeclareLaunchArgument(
            'urdf_file',
            default_value='/tmp/my_robot_description/fr3_gazebo.urdf',
        ),
        DeclareLaunchArgument(
            'world',
            default_value=PathJoinSubstitution([
                FindPackageShare('my_robot_description'),
                'worlds',
                'empty.world',
            ]),
        ),
        DeclareLaunchArgument(
            'world_name',
            default_value='empty',
            description='Gazebo world name used by cleanup services before spawning.',
        ),
        DeclareLaunchArgument(
            'spawn_human_markers',
            default_value='true',
            description='Spawn shoulder, elbow, and wrist marker spheres in Gazebo.',
        ),
        DeclareLaunchArgument(
            'human_marker_x',
            default_value='0.55',
            description='Gazebo world x position for the shoulder/elbow/wrist marker model.',
        ),
        DeclareLaunchArgument(
            'human_marker_y',
            default_value='0.0',
            description='Gazebo world y position for the shoulder/elbow/wrist marker model.',
        ),
        DeclareLaunchArgument(
            'human_marker_z',
            default_value='0.75',
            description='Gazebo world z position for the shoulder/elbow/wrist marker model.',
        ),
        DeclareLaunchArgument(
            'human_marker_spacing',
            default_value='0.25',
            description='Initial spacing between wrist, elbow, and shoulder markers.',
        ),
        SetEnvironmentVariable(
            name='IGN_GAZEBO_RESOURCE_PATH',
            value=PathJoinSubstitution([
                FindPackageShare('franka_description'),
                '..',
            ]),
        ),
        SetEnvironmentVariable(
            name='GZ_SIM_RESOURCE_PATH',
            value=PathJoinSubstitution([
                FindPackageShare('franka_description'),
                '..',
            ]),
        ),
        OpaqueFunction(function=generate_fr3_urdf),
        gz_launch,
        gazebo_set_pose_bridge,
        robot_state_publisher,
        TimerAction(period=3.0, actions=cleanup_existing_models),
        TimerAction(period=4.5, actions=[spawn_robot]),
        TimerAction(period=5.0, actions=[
            spawn_wrist_marker,
            spawn_elbow_marker,
            spawn_shoulder_marker,
        ]),
    ])
