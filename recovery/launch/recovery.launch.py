"""Load a saved map and recover without restarting the robot or simulator."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def launch_nodes(context):
     share = get_package_share_directory('recovery')
     map_path = os.path.abspath(
          os.path.expanduser(LaunchConfiguration('map').perform(context))
     )

     # if there is not a map file, return error
     if not os.path.isfile(map_path):
          raise FileNotFoundError(
               f'Saved map YAML not found: {map_path}. '
               'Pass map:=/absolute/path/to/map.yaml'
          )

     # reduce redundancy by allowing using sim time or not
     use_sim_time = ParameterValue(
          LaunchConfiguration('use_sim_time'), value_type=bool
     )
     common = {'use_sim_time': use_sim_time}

     return [
          # simple map server
          Node(
               package='nav2_map_server',
               executable='map_server',
               name='map_server',
               parameters=[common, {'yaml_filename': map_path}],
               output='screen',
          ),

          # One adaptive AMCL profile handles localization and normal driving.
          Node(
               package='nav2_amcl',
               executable='amcl',
               name='amcl',
               output='screen',
               parameters=[
                    os.path.join(share, 'config', 'amcl_params.yaml'),
                    common,
               ],
          ),

          # life cycle node to bringup amcl and map server
          Node(
               package='nav2_lifecycle_manager',
               executable='lifecycle_manager',
               name='localization_lifecycle_manager',
               output='screen',
               parameters=[
                    common,
                    {'autostart': True, 'node_names': ['map_server', 'amcl']},
               ],
          ),

          # laser filter for amcl to localize better
          Node(
               package='laser_filters',
               executable='scan_to_scan_filter_chain',
               name='scan_to_scan_filter_chain',
               output='screen',
               parameters=[
                    os.path.join(share, 'config', 'laserFilter_params.yaml'),
                    common,
               ],
               remappings=[('scan', '/scan'), ('scan_filtered', '/scan_filtered')],
          ),

          # A* planner node
          Node(
               package='planning',
               executable='path_planner.py',
               name='path_planner',
               parameters=[common],
               output='screen',
               remappings=[('/goal_pose', '/recovery/navigation_goal')],
          ),

          # controller node
          Node(
               package='control',
               executable='controller.py',
               name='controller',
               parameters=[common],
               output='screen',
               remappings=[
                    ('/move_base_simple/goal', '/recovery/controller_direct_goal'),
               ],
          ),

          # Keep processing fresh scans even when the robot is stationary.
          Node(
               package='recovery',
               executable='amcl_recovery.py',
               name='amcl_recovery',
               output='screen',
               parameters=[common],
          ),

          # Initialize AMCL and reject goals until its pose uncertainty is small.
          Node(
               package='recovery',
               executable='recovery_manager.py',
               name='recovery_manager',
               output='screen',
               parameters=[
                    os.path.join(share, 'config', 'amcl_params.yaml'),
                    common,
                    {
                         'global_localization': ParameterValue(
                         LaunchConfiguration('global_localization'),
                         value_type=bool,
                         ),
                    },
               ],
          ),

          # rviz node
          Node(
               package='rviz2',
               executable='rviz2',
               name='recovery_rviz',
               output='screen',
               condition=IfCondition(LaunchConfiguration('rviz')),
               arguments=['-d', os.path.join(share, 'rviz', 'recovery.rviz')],
               parameters=[common],
          ),
     ]


def generate_launch_description():
     return LaunchDescription(
          [
               # lauch the map server first with the saved map file
               DeclareLaunchArgument(
                    'map',
                    default_value='explored_map.yaml',
                    description='Saved occupancy-map YAML from exploration',
               ),
               DeclareLaunchArgument('use_sim_time', default_value='false'),

               # launch rviz
               DeclareLaunchArgument('rviz', default_value='true'),
               DeclareLaunchArgument(
                    'global_localization',
                    default_value='true',
                    description='Start with particles over the entire map',
               ),

               OpaqueFunction(function=launch_nodes),
          ]
     )
