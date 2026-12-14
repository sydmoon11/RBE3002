"""Run exploration on a physical TurtleBot3.

The TurtleBot bringup must already be running on the robot. It supplies the
laser scan, odometry, robot transforms, and motor interface used here.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    exploration_share = get_package_share_directory('exploration')

    rviz_config_path = os.path.join(
        exploration_share, 'rviz', 'exploration.rviz'
    )
    slam_params_path = os.path.join(
        exploration_share, 'config', 'slam_params.yaml'
    )
    amcl_params_path = os.path.join(
        exploration_share, 'config', 'amcl_params.yaml'
    )

    # SLAM Toolbox saves <map_name>.pgm and <map_name>.yaml. A relative name
    # puts both files in the directory from which ros2 launch was invoked.
    map_name_argument = DeclareLaunchArgument(
        'map_name',
        default_value='explored_map',
        description='Output map path without a .yaml or .pgm extension',
    )
    map_name = LaunchConfiguration('map_name')

    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('slam_toolbox'),
            'launch',
            'online_async_launch.py',
        )),
        launch_arguments={
            'use_sim_time': 'false',
            'slam_params_file': slam_params_path,
            'autostart': 'true',
            'use_lifecycle_manager': 'false',
        }.items(),
    )

    laser_filter_config = os.path.join(
        exploration_share,
        'config',
        'laserFilter_params.yaml'
    )

    # These nodes are started by explorer_manager after mapping is complete.
    map_server = Node(
        package='nav2_map_server',
        executable='map_server',
        name='map_server',
        output='screen',
        parameters=[{
            'use_sim_time': False,
            'yaml_filename': PythonExpression(["'", map_name, ".yaml'"]),
        }],
    )

    amcl = Node(
        package='nav2_amcl',
        executable='amcl',
        name='amcl',
        output='screen',
        # The later dictionary overrides use_sim_time from the shared YAML.
        parameters=[amcl_params_path, {'use_sim_time': False}],
    )

    localization_lifecycle_manager = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='localization_lifecycle_manager',
        output='screen',
        parameters=[{
            'use_sim_time': False,
            'autostart': False,
            'node_names': ['map_server', 'amcl'],
        }],
    )

    dummy_client = Node(
        package='planning',
        executable='dummy_planner_client.py',
        name='dummy_planner_client',
        output='screen',
        parameters=[{'use_sim_time': False}],
    )

    planning = Node(
        package='planning',
        executable='path_planner.py',
        name='path_planner',
        output='screen',
        parameters=[{'use_sim_time': False}],
    )

    controller = Node(
        package='control',
        executable='controller.py',
        name='controller',
        output='screen',
        parameters=[{'use_sim_time': False}],
        remappings=[('/move_base_simple/goal', '/controller/direct_goal')],
    )

    frontier_explorer = Node(
        package='exploration',
        executable='frontier_explorer.py',
        name='frontier_explorer',
        output='screen',
        parameters=[{'use_sim_time': False}],
    )

    explorer_manager = Node(
        package='exploration',
        executable='explorer_manager.py',
        name='explorer_manager',
        output='screen',
        parameters=[{
            'use_sim_time': False,
            'map_file_name': map_name,
        }],
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config_path],
        parameters=[{'use_sim_time': False}],
    )

    laser_filter = Node(
        package='laser_filters',
        executable='scan_to_scan_filter_chain',
        name='scan_to_scan_filter_chain',
        parameters=[
            laser_filter_config,
            {'use_sim_time': False}
        ],
        remappings=[
            ('scan', '/scan'),
            ('scan_filtered', '/scan_filtered')
        ],
        output='screen'
    )

    return LaunchDescription([
        map_name_argument,
        slam,
        map_server,
        amcl,
        localization_lifecycle_manager,
        rviz,
        dummy_client,
        planning,
        controller,
        frontier_explorer,
        explorer_manager,
        laser_filter
    ])
