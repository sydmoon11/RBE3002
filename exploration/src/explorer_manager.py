#!/usr/bin/env python3

"""Request exploration goals in response to navigation state changes."""

import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from lifecycle_msgs.msg import Transition
from lifecycle_msgs.srv import ChangeState
from nav2_msgs.srv import ManageLifecycleNodes
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data,
)
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from slam_toolbox.srv import Pause, SaveMap
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener


class ExplorerManager(Node):
    def __init__(self):
        super().__init__('explorer_manager')

        self.declare_parameter('completion_confirmation_count', 2)
        self.declare_parameter('map_file_name', 'explored_map')
        self.completion_confirmation_count = int(
            self.get_parameter('completion_confirmation_count').value
        )
        if self.completion_confirmation_count < 1:
            raise ValueError('completion_confirmation_count must be at least 1')
        self.map_file_name = str(self.get_parameter('map_file_name').value)
        if not self.map_file_name:
            raise ValueError('map_file_name cannot be empty')

        # Receive the controller's latest state even after a late start.
        status_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.status_subscription = self.create_subscription(
            String,
            '/navigation_status',
            self.handle_navigation_status,
            status_qos,
        )

        # The timer retries only while a new frontier request is needed.
        self.frontier_client = self.create_client(Trigger, '/select_frontier')
        self.save_map_client = self.create_client(
            SaveMap, '/slam_toolbox/save_map'
        )
        self.pause_slam_client = self.create_client(
            Pause, '/slam_toolbox/pause_new_measurements'
        )
        self.slam_lifecycle_client = self.create_client(
            ChangeState, '/slam_toolbox/change_state'
        )
        self.localization_client = self.create_client(
            ManageLifecycleNodes,
            '/localization_lifecycle_manager/manage_nodes',
        )
        self.initial_pose_publisher = self.create_publisher(
            PoseWithCovarianceStamped, '/initialpose', 10
        )
        self.goal_publisher = self.create_publisher(
            PoseStamped, '/goal_pose', 10
        )
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Give SLAM at least one second and three filtered scans before moving.
        self.startup_scan_count = 0
        self.first_scan_time = None
        self.scan_subscription = self.create_subscription(
            LaserScan, '/scan_filtered', self.handle_scan, qos_profile_sensor_data
        )
        self.retry_timer = self.create_timer(1.0, self.request_frontier)

        # Track the asynchronous request and exploration state.
        self.waiting_to_request = False
        self.request_pending = False
        self.started = False
        self.finished = False
        self.completion_confirmed = False
        self.empty_frontier_count = 0
        self.map_save_pending = False
        self.map_saved = False
        self.slam_pause_pending = False
        self.slam_paused = False
        self.slam_deactivation_pending = False
        self.slam_deactivated = False
        self.localization_start_pending = False
        self.localization_started = False
        self.amcl_initial_pose = None
        self.initial_robot_pose = None
        self.localization_started_time = None
        self.return_goal_published = False

    def handle_scan(self, _message: LaserScan):
        """Count the first three lidar scans and time startup with the ROS clock."""
        if self.startup_scan_count < 3:
            if self.first_scan_time is None:
                self.first_scan_time = self.get_clock().now()
            self.startup_scan_count += 1

    def handle_navigation_status(self, message: String):
        """Request a goal initially and after each completed route."""
        if self.finished:
            return

        # IDLE starts exploration; success advances to the next goal.
        if message.data == 'IDLE' and not self.started:
            self.started = True
            self.waiting_to_request = True
        elif message.data == 'SUCCEEDED':
            self.empty_frontier_count = 0
            self.waiting_to_request = True
        elif message.data == 'FAILED':
            self.waiting_to_request = False
            self.finished = True
            self.get_logger().error('Navigation failed; exploration stopped')

    def request_frontier(self):
        """Call the explorer once its service and map data are ready."""
        if self.completion_confirmed:
            self.request_map_save()
            return

        # The startup wait begins with the first scan, so a slow lidar cannot
        # consume the delay before it starts publishing. Later goals do not wait.
        if self.startup_scan_count < 3:
            return
        elapsed = self.get_clock().now() - self.first_scan_time
        if elapsed.nanoseconds < 1_000_000_000:
            return

        # Record home before allowing the first exploration movement.
        if self.initial_robot_pose is None:
            self.remember_initial_robot_pose()
            if self.initial_robot_pose is None:
                return

        # Prevent duplicate requests while one is already in progress.
        if (not self.waiting_to_request or self.request_pending
                or not self.frontier_client.service_is_ready()):
            return

        self.request_pending = True
        # Handle the service result without blocking status callbacks.
        future = self.frontier_client.call_async(Trigger.Request())
        future.add_done_callback(self.handle_frontier_response)

    def handle_frontier_response(self, future):
        """Retry temporary failures and stop when exploration is complete."""
        self.request_pending = False
        try:
            response = future.result()
        except Exception as error:
            self.get_logger().warning(f'Frontier request failed: {error}')
            return

        if response.success:
            self.waiting_to_request = False
            self.empty_frontier_count = 0
            self.get_logger().info(response.message)
        elif response.message in (
            'No frontier cells remain',
            'All frontier clusters are below minimum size',
            'No frontier cluster is reachable',
        ):
            self.empty_frontier_count += 1
            if self.empty_frontier_count >= self.completion_confirmation_count:
                self.waiting_to_request = False
                self.finished = True
                self.completion_confirmed = True
                self.get_logger().info('Exploration complete')
            else:
                self.get_logger().info(
                    f'{response.message} '
                    f'({self.empty_frontier_count}/'
                    f'{self.completion_confirmation_count})'
                )
        else:
            self.empty_frontier_count = 0
            if response.message.startswith('Waiting for'):
                self.get_logger().info(response.message)
            else:
                self.waiting_to_request = False
                self.finished = True
                self.get_logger().warning(
                    f'Exploration stopped: {response.message}'
                )

    def request_map_save(self):
        """Save the completed occupancy map through SLAM Toolbox."""
        if self.map_saved:
            self.continue_localization_handoff()
            self.request_return_home()
            return

        if (self.map_save_pending
                or not self.save_map_client.service_is_ready()):
            return

        request = SaveMap.Request()
        request.name.data = self.map_file_name
        self.map_save_pending = True
        future = self.save_map_client.call_async(request)
        future.add_done_callback(self.handle_map_save_response)

    def handle_map_save_response(self, future):
        """Report whether SLAM Toolbox wrote the map files."""
        self.map_save_pending = False
        try:
            response = future.result()
        except Exception as error:
            self.get_logger().warning(f'Map save request failed: {error}')
            return

        if response.result == SaveMap.Response.RESULT_SUCCESS:
            self.map_saved = True
            self.remember_robot_pose()
            self.get_logger().info(
                f'Saved map to {self.map_file_name}.pgm and '
                f'{self.map_file_name}.yaml'
            )
            self.continue_localization_handoff()
        else:
            self.get_logger().warning(
                f'SLAM Toolbox could not save the map (code {response.result})'
            )

    def continue_localization_handoff(self):
        """Advance from mapping to static-map localization."""
        if self.amcl_initial_pose is None:
            self.remember_robot_pose()
            if self.amcl_initial_pose is None:
                return

        if not self.slam_paused:
            self.request_slam_pause()
        elif not self.slam_deactivated:
            self.request_slam_deactivation()
        elif not self.localization_started:
            self.request_localization_start()

    def remember_robot_pose(self):
        """Keep the final SLAM pose for AMCL initialization."""
        try:
            transform = self.tf_buffer.lookup_transform(
                'map', 'base_footprint', Time()
            )
        except TransformException as error:
            self.get_logger().warning(
                f'Could not preserve the robot pose for AMCL: {error}'
            )
            return

        pose = PoseWithCovarianceStamped()
        pose.header.frame_id = 'map'
        pose.pose.pose.position.x = transform.transform.translation.x
        pose.pose.pose.position.y = transform.transform.translation.y
        pose.pose.pose.position.z = transform.transform.translation.z
        pose.pose.pose.orientation = transform.transform.rotation
        pose.pose.covariance[0] = 0.0025
        pose.pose.covariance[7] = 0.0025
        pose.pose.covariance[35] = 0.0025
        self.amcl_initial_pose = pose

    def remember_initial_robot_pose(self):
        """Record the robot's map pose before exploration starts."""
        try:
            transform = self.tf_buffer.lookup_transform(
                'map', 'base_footprint', Time()
            )
        except TransformException:
            return

        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.pose.position.x = transform.transform.translation.x
        pose.pose.position.y = transform.transform.translation.y
        pose.pose.position.z = transform.transform.translation.z
        pose.pose.orientation = transform.transform.rotation
        self.initial_robot_pose = pose
        self.get_logger().info('Recorded the initial robot position')

    def request_slam_pause(self):
        """Freeze the saved map by stopping new SLAM measurements."""
        if (self.slam_paused or self.slam_pause_pending
                or not self.pause_slam_client.service_is_ready()):
            return

        self.slam_pause_pending = True
        future = self.pause_slam_client.call_async(Pause.Request())
        future.add_done_callback(self.handle_slam_pause_response)

    def handle_slam_pause_response(self, future):
        """Confirm that SLAM stopped changing the completed map."""
        self.slam_pause_pending = False
        try:
            response = future.result()
        except Exception as error:
            self.get_logger().warning(f'Could not pause SLAM: {error}')
            return

        self.slam_paused = response.status
        if self.slam_paused:
            self.get_logger().info('SLAM paused')
            self.continue_localization_handoff()
        else:
            self.get_logger().warning('SLAM did not enter the paused state')

    def request_slam_deactivation(self):
        """Stop SLAM from publishing map-to-odom before AMCL starts."""
        if (self.slam_deactivation_pending
                or not self.slam_lifecycle_client.service_is_ready()):
            return

        request = ChangeState.Request()
        request.transition.id = Transition.TRANSITION_DEACTIVATE
        self.slam_deactivation_pending = True
        future = self.slam_lifecycle_client.call_async(request)
        future.add_done_callback(self.handle_slam_deactivation)

    def handle_slam_deactivation(self, future):
        """Continue only after SLAM releases the map transform."""
        self.slam_deactivation_pending = False
        try:
            response = future.result()
        except Exception as error:
            self.get_logger().warning(f'Could not deactivate SLAM: {error}')
            return

        self.slam_deactivated = response.success
        if self.slam_deactivated:
            self.get_logger().info('SLAM deactivated')
            self.continue_localization_handoff()
        else:
            self.get_logger().warning('SLAM deactivation was rejected')

    def request_localization_start(self):
        """Load the saved map and activate map_server and AMCL."""
        if (self.localization_start_pending
                or not self.localization_client.service_is_ready()):
            return

        request = ManageLifecycleNodes.Request()
        request.command = ManageLifecycleNodes.Request.STARTUP
        self.localization_start_pending = True
        future = self.localization_client.call_async(request)
        future.add_done_callback(self.handle_localization_start)

    def handle_localization_start(self, future):
        """Initialize AMCL at the final pose reported by SLAM."""
        self.localization_start_pending = False
        try:
            response = future.result()
        except Exception as error:
            self.get_logger().warning(
                f'Could not start static-map localization: {error}'
            )
            return

        self.localization_started = response.success
        if not self.localization_started:
            self.get_logger().warning('AMCL localization failed to start')
            return

        if self.amcl_initial_pose is not None:
            self.amcl_initial_pose.header.stamp = (
                self.get_clock().now().to_msg()
            )
            self.initial_pose_publisher.publish(self.amcl_initial_pose)
        self.localization_started_time = self.get_clock().now()
        self.get_logger().info('Using the saved map with AMCL localization')

    def request_return_home(self):
        """Send the starting position after AMCL has settled."""
        if (not self.localization_started or self.return_goal_published
                or self.initial_robot_pose is None
                or self.localization_started_time is None):
            return

        elapsed = self.get_clock().now() - self.localization_started_time
        if elapsed.nanoseconds < 2_000_000_000:
            return

        self.initial_robot_pose.header.stamp = self.get_clock().now().to_msg()
        self.goal_publisher.publish(self.initial_robot_pose)
        self.return_goal_published = True
        self.get_logger().info('Returning to the initial robot position')


def main(args=None):
    rclpy.init(args=args)
    node = ExplorerManager()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
