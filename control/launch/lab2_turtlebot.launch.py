import os

from ament_index_python import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    """Launch the Lab 2 nodes for a physical TurtleBot.

    The TurtleBot bringup should be running separately before this launch file
    is started. Unlike lab2_sim.launch.py, this file does not start Gazebo and
    does not enable simulated time.
    """

    rviz_config = os.path.join(
        get_package_share_directory('control'),
        'rviz',
        'control_pkg.rviz',
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config],
        parameters=[{'use_sim_time': False}],
        output='screen',
    )

    static_transform = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='odom_to_map_static_transform',
        arguments=[
            '0.5', '0.2', '0',
            '0.78', '0', '0',
            'odom', 'map',
        ],
        output='screen',
    )

    controller = Node(
        package='control',
        executable='controller.py',
        name='controller',
        parameters=[{'use_sim_time': False}],
        output='screen',
    )

    return LaunchDescription([
        rviz,
        static_transform,
        controller,
    ])
