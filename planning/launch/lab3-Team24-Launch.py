import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
import launch_ros.actions
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource

def generate_launch_description():

    # map file path for simple_map
    map_file_path = os.path.join(
        get_package_share_directory('planning'), 
        'maps',
        'weird_map.yaml'
    )

    rviz_config_path = os.path.join(
        get_package_share_directory('planning'),
        'rviz',
        'lab3_config.rviz')

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([os.path.join(
            get_package_share_directory('turtlebot3_gazebo'), 'launch'), '/empty_world.launch.py']),
        launch_arguments = [
            ('use_sim_time', 'True')
        ]
    )

    # map_server node
    map_server = Node(
        package='nav2_map_server',
        executable='map_server',
        name='map_server',
        output='screen',
        parameters=[{'yaml_filename':map_file_path}]
    )

    # path planner client node
    dummy_client = Node(
        package='planning',
        executable='dummy_planner_client.py',
        name='dummy_planner_client',
        output='screen',
    )

    
    # start the node lifecyle manager
    lifecycle_manager = launch_ros.actions.Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager',
        output='screen',
        emulate_tty=True,
        parameters=[{'use_sim_time': True},
                    {'autostart': True},
                    {'node_names': ['map_server']}]
    ) 

    # map to odom static transform
    static_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='static_map_to_odom',
        arguments=["0.5", "0.2", "0", "0.78", "0", "0", "odom", "map"],
        output='screen'
    )


    # odom to base_link transform, remove if running sim or real robot
    static_tf_fake_robot = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='static_odom_robot',
        arguments=["0", "0", "0", "0.", "0", "0", "odom", "base_link"],
        output='screen'
    )

    # launch rviz2
    rviz2 = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config_path],
        parameters=[{'use_sim_time': True}],
    )

    planning = Node(
        package='planning',
        executable='path_planner.py',
        name='path_planner',
        parameters=[{'use_sim_time': True}],
        output='screen'
    )

    controller = Node(
        package='control',
        executable='controller.py',
        name='controller',
        parameters=[{'use_sim_time': True}],
        output='screen'
    )


    return LaunchDescription([ # return all of the launch functions
        map_server,
        gz_sim,
        lifecycle_manager, 
        static_tf_fake_robot,
        static_tf,
        rviz2,
        dummy_client, 
        planning, 
        controller
    ])