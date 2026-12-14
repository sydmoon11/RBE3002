#!/usr/bin/env python3
from copy import deepcopy

import numpy as np
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TwistStamped
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from std_srvs.srv import Empty

class recoveryAMCL_manager(Node):

    def __init__(self):

        super().__init__('AMCLRecoveryManager')

        # Set some parameters (for testing purposes, can permanently fix later in the launch file)
        self.declare_parameter('localization_duration', 10.0)
        self.declare_parameter('global_localization', True)
        self.declare_parameter('localization_spin_speed', 0.0)
        self.declare_parameter('max_position_stddev', 0.25)
        self.declare_parameter('max_yaw_stddev', 0.25)

        # Retrieve parameter values and assign to global variables
        self.localization_duration = self.get_parameter('localization_duration').value
        self.global_localization = self.get_parameter('global_localization').value
        self.spin_speed = self.get_parameter('localization_spin_speed').value
        self.max_position_stddev = self.get_parameter('max_position_stddev').value
        self.max_yaw_stddev = self.get_parameter('max_yaw_stddev').value
        limits = [self.max_position_stddev, self.max_yaw_stddev]
        if not np.isfinite(limits).all() or min(limits) <= 0.0:
            raise ValueError('Covariance reporting limits must be finite and positive')

        # Set initial timer varialbes to zero, configure a new system
        self.started_at = None 
        self.initialization_pending = False
        self.ready = False
        self.queued_goal = None
        self.latest_covariance_summary = 'waiting for an AMCL pose'
        self.last_covariance_report_time = None

        # QOS profile 
        latch = QoSProfile(depth = 1, durability = DurabilityPolicy.TRANSIENT_LOCAL)    

        # Create service clients
        # Check AMCL lifecycle state and initialize particles on the saved map.
        self.state_client = self.create_client(GetState, '/amcl/get_state')
        self.global_client = self.create_client(Empty, '/reinitialize_global_localization')

        # Create publishers
        # Goal publisher => forward navigation goals to path_planner (etc...)
        self.goal_publisher = self.create_publisher(PoseStamped, '/recovery/navigation_goal', 10)
        self.velocity_publisher = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.status_publisher = self.create_publisher(String, '/recovery/status', latch)
        self.display_pose_publisher = self.create_publisher(
            PoseWithCovarianceStamped, '/recovery/amcl_pose', latch)

        # Create subscribers
        self.create_subscription(
            PoseWithCovarianceStamped, '/amcl_pose', self.on_amcl_pose, latch)
        self.create_subscription(PoseStamped, '/move_base_simple/goal', self.on_goal, 10)
        self.create_subscription(PoseStamped, '/goal_pose', self.on_goal, 10)

        # Use node ROS clock to refresh at 10 hz, initially set status to await AMCL input
        self.timer = self.create_timer(0.1, self.tick)
        self.publish_status('WAITING_FOR_AMCL')

    def on_amcl_pose(self, message):
        """Observe raw AMCL uncertainty and publish a roundoff-safe RViz copy."""
        covariance = np.asarray(message.pose.covariance).reshape(6, 6)
        if not np.isfinite(covariance).all():
            self.latest_covariance_summary = 'invalid covariance (NaN or infinity)'
            return

        indices = np.ix_([0, 1, 5], [0, 1, 5])
        planar = covariance[indices]
        planar = (planar + planar.T) * 0.5
        eigenvalues, eigenvectors = np.linalg.eigh(planar)
        if eigenvalues[0] < -1e-9:
            self.latest_covariance_summary = (
                f'invalid covariance (negative eigenvalue {eigenvalues[0]:.3g})')
            return

        # Tiny negative variances can result from roundoff in a collapsed cloud.
        stddev = np.sqrt(np.maximum(np.diag(planar), 0.0))
        within_limits = (
            stddev[0] <= self.max_position_stddev
            and stddev[1] <= self.max_position_stddev
            and stddev[2] <= self.max_yaw_stddev
        )
        self.latest_covariance_summary = (
            f'stddev x={stddev[0]:.3f} m, y={stddev[1]:.3f} m, '
            f'yaw={stddev[2]:.3f} rad; '
            f'{"within" if within_limits else "above"} reporting limits '
            f'({self.max_position_stddev:.3f} m, {self.max_yaw_stddev:.3f} rad)'
        )

        # Only the RViz copy is adjusted; AMCL's original message is untouched.
        if eigenvalues[0] < 0.0:
            planar = (eigenvectors * np.maximum(eigenvalues, 1e-12)) @ eigenvectors.T
        covariance = covariance.copy()
        covariance[indices] = planar
        display_pose = deepcopy(message)
        display_pose.pose.covariance = covariance.ravel().tolist()
        self.display_pose_publisher.publish(display_pose)

    def report_covariance(self, now):
        """Report uncertainty without using it to gate the startup deadline."""
        self.get_logger().info(
            f'Localization {now - self.started_at:.1f}/'
            f'{self.localization_duration:.1f} s: {self.latest_covariance_summary}')
        self.last_covariance_report_time = now

    def publish_status(self, status):

        # Publish status for monitering, send to log for debugging
        self.status_publisher.publish(String(data = status))
        self.get_logger().info(status)

    def send_speed(self, angular = 0.0):

        command = TwistStamped()
        command.header.stamp = self.get_clock().now().to_msg()
        command.twist.angular.z = angular
        self.velocity_publisher.publish(command)

    def on_goal(self, message): 

        # Check if the ready flag is true or false (initialized as false)
        # true means the localization window has eneded and navigation can begin 
        if self.ready: 
            self.goal_publisher.publish(message)
        else:
            self.queued_goal = message
            self.get_logger().info('Goal stored in queue until localization period ends')

    def tick(self):
        # Executes once every 10HZ
        # If startup complete, we can allow navigation to take over, so we just exit
        if self.ready: 
            return

        # Keep robot stationary if the start timer has not yet begun
        if self.started_at is None:
            self.send_speed()
           # Return true if an available lifecycle service, no pending initialization, and an available global localization service if enabled
            if (not self.initialization_pending and self.state_client.service_is_ready() and (not self.global_localization or self.global_client.service_is_ready())):
                # Call on_amcl_state to handle result, return
                # Indicate an initialization operation is underway, preventing a repeat call
                self.initialization_pending = True 
                # Store returned future, send asynchronous request to AMCL
                future = self.state_client.call_async(GetState.Request())
                # Call on_amcl_state when the future completes
                future.add_done_callback(self.on_amcl_state)
            return

        # Time conversion to seconds 
        now = (self.get_clock().now().nanoseconds) / 1e9

        if now - self.started_at >= self.localization_duration:

            # Always report the final observation, even if high or unavailable.
            self.report_covariance(now)
            # if the localization duration has passed, enable navigation (note we do not need to re enable this once it happens)
            self.send_speed()
            self.ready = True
            self.publish_status('READY')
            self.get_logger().info('Localization window finished, Phase 2 navigation active')
            # If the queue has a goal
            if self.queued_goal is not None:
                # Use the current PoseStamped msg time instead of the time the goal was queued
                self.queued_goal.header.stamp = self.get_clock().now().to_msg()
                self.goal_publisher.publish(self.queued_goal)
                self.queued_goal = None
            # End the timer we were using for localization, thus stopping tick from executing
            self.timer.cancel()
            return

        if (self.last_covariance_report_time is None
                or now - self.last_covariance_report_time >= 1.0):
            self.report_covariance(now)

        # This portion of code should only be reached during the 10 second window before navigation starts
        self.send_speed(self.spin_speed)
        # amcl_recovery.py alone requests stationary scan updates.

    def on_amcl_state(self, future):

        # Retry until the AMCL process is activated
        try: 

            # If the future result state is not active
            if future.result().current_state.id != State.PRIMARY_STATE_ACTIVE:
                self.initialization_pending = False
                return

            # Request global partcicle initilization if global localization is True (enabled)
            if self.global_localization:
                future = self.global_client.call_async(Empty.Request())
                # Call global reset upon completion
                future.add_done_callback(self.on_global_reset)

            else:
                self.start_localization()

        except Exception as error: 
            self.initialization_pending = False
            self.get_logger().warning(f'AMCL failure to return state: {error}')

    def on_global_reset (self, future):

        try:
            # Verify the result does not throw an error
            future.result()
            # start the timer if the above call doesnt give an error
            self.start_localization()

        except Exception as error: 
            # Reset the pending flag to allow for another fresh pass at initialization
            self.initialization_pending = False
            # Print the error to console
            self.get_logger().warning(f'Global localization request failed: {error}')

    def start_localization(self): 

        # Record startup time
        self.started_at = self.get_clock().now().nanoseconds / 1e9
        self.latest_covariance_summary = 'waiting for an AMCL pose'
        self.last_covariance_report_time = None
        self.publish_status('LOCALIZING')

def main(args = None):
    rclpy.init(args = args)
    node = recoveryAMCL_manager()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok() and not node.ready:
            node.send_speed()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
