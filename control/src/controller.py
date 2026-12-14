#!/usr/bin/env python3

import rclpy
import math
from collections import deque
from copy import deepcopy
from rclpy.node import Node
from rclpy.duration import Duration
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import TwistStamped, PoseStamped
from std_msgs.msg import String
from scipy.spatial.transform import Rotation 
from tf2_ros.transform_listener import TransformListener
from tf2_ros.buffer import Buffer
from tf2_ros import TransformException
import tf2_geometry_msgs

# TODO: import the chosen callback group type from rclpy.executors
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy


class PIDController:
    """PID with bounded output and conditional integration to avoid windup."""

    def __init__(
        self,
        kp,
        ki,
        kd,
        lower_limit,
        upper_limit,
        angular=False,
        integral_window_size=50,
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.lower_limit = lower_limit
        self.upper_limit = upper_limit
        self.angular = angular
        self.integral_window_size = integral_window_size
        if self.integral_window_size < 1:
            raise ValueError('integral window size must be at least 1')
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.integral_samples = deque(maxlen=self.integral_window_size)
        self.previous_error = None

    def update(self, error, dt):
        if dt <= 0.0:
            raise ValueError('PID time step must be positive')

        # getting d value
        derivative = 0.0
        if self.previous_error is not None:
            change = error - self.previous_error
            if self.angular:
                change = math.atan2(math.sin(change), math.cos(change))
            derivative = change / dt

        # getting i value
        candidate_samples = deque(
            self.integral_samples,
            maxlen=self.integral_window_size,
        )
        if self.ki:
            candidate_samples.append(error * dt)
        integral = sum(candidate_samples)

        # calculating output
        output = self.kp * error + self.ki * integral + self.kd * derivative

        # Make sure that the integral doesn't go above and beyond to make an integral wind up
        if (self.lower_limit <= output <= self.upper_limit
                or (output > self.upper_limit and error < 0.0)
                or (output < self.lower_limit and error > 0.0)):
            self.integral = integral
            self.integral_samples = candidate_samples

        self.previous_error = error
        output = (self.kp * error + self.ki * self.integral
                  + self.kd * derivative)
        return max(self.lower_limit, min(self.upper_limit, output))


class Controller(Node):
    def __init__(self):

        # TODO: Initialize node, name it 'controller'
        super().__init__('controller')

        # Initialize current robot pose
        self.px = 0.0
        self.py = 0.0
        self.pth = 0.0

        # TODO: create a callback group for the '/odom', '/move_base_simple/goal '/nav_path' subscriptions
            # visit ths page of the ROS 2 docs for guidance:
            # https://docs.ros.org/en/jazzy/Concepts/Intermediate/About-Executors.html#callback-groups
        self.cb_group = ReentrantCallbackGroup() # i used reentrant so odometry can keep updating while the robot is moving

        # TODO: Subscribe to the '/odom' topic, call self.update.odometry when messages are published to that topic
        self.sub_odom = self.create_subscription(Odometry, '/odom', self.update_odometry, 10, callback_group=self.cb_group)
        
        # TODO: Subscribe to the '/nav_path' topic that contains Path messages published by the path_generator node
        self.sub_path = self.create_subscription(
            Path, '/nav_path', self.handle_path, 10,
            callback_group=self.cb_group
        )

        # TODO: Subscribe to the '/move_base_simple/goal' topic that contains PoseStamped messages published by RVIZ 
        self.sub_goal = self.create_subscription(PoseStamped, '/move_base_simple/goal', self.go_to, 10, callback_group=self.cb_group)

        # TODO: Publish TwistStamped messages to the '/cmd_vel' topic.
        self.publisher_ = self.create_publisher(TwistStamped, '/cmd_vel', 10)

        status_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.status_publisher = self.create_publisher(
            String, '/navigation_status', status_qos
        )
        self.navigation_status = None
        self.navigation_active = False

        # TODO create a transform listener + TF buffer
            # https://docs.ros.org/en/jazzy/Tutorials/Intermediate/Tf2/Writing-A-Tf2-Listener-Py.html
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        # saving the newest goal
        self.target_x = None
        self.target_y = None
        self.path_queue = deque()

        # Align to each new waypoint, then steer while driving toward it.
        self.driving_started = False

        # This lets you use the command 
        # MSG_IN_NEW_FRAME = self._tf_buffer.transform(MSG_TO_BE_TRANSFORMED,NEW_FRAME, rclpy.duration.Duration(seconds=1))
        # that I found helpful


        # Conservative baseline for the 20 Hz control loop. Proportional gain
        # does most of the work; small I/D terms remove steady error and damp
        # motion without strongly amplifying odometry noise.
        self.kp_a = 7.5
        self.ki_a = 0.001
        self.kd_a = 0.2
        self.kp_m = 15.0
        self.ki_m = 0.01
        self.kd_m = 0.3

        self.max_linear_speed = 0.5
        self.max_linear_acceleration = 5.0
        self.max_angular_speed = 2.0
        self.max_angular_acceleration = 10.0
        self.previous_linear_speed = 0.0
        self.previous_angular_speed = 0.0

        # Angular pid and linear pid
        self.angular_pid = PIDController(
            self.kp_a, self.ki_a, self.kd_a,
            -self.max_angular_speed, self.max_angular_speed, angular=True
        )
        self.linear_pid = PIDController(
            self.kp_m, self.ki_m, self.kd_m, 0.0, self.max_linear_speed
        )

        # Run at 20 Hz so acceleration-limited commands change in small steps.
        self.control_period = 0.05
        self._reset_pid()
        self.timer = self.create_timer(
            self.control_period,
            lambda: self.navigate(self.target_x, self.target_y)
        )
        self._publish_status('IDLE')

    def _publish_status(self, status: str, force: bool = False):
        """Publish a navigation state only when it changes."""
        if status == self.navigation_status and not force:
            return
        self.navigation_status = status
        message = String()
        message.data = status
        self.status_publisher.publish(message)

    def _reset_pid(self):
        """Discard control history when a target changes or timing resets."""
        self.angular_pid.reset()
        self.linear_pid.reset()
        self._last_pid_time = None

    def update_odometry(self, msg: Odometry):
        '''
        A callback that updates the current pose of the robot
        :param msg [Odometry] the current odometry information
        '''
        
        self.px = msg.pose.pose.position.x
        self.py = msg.pose.pose.position.y

        quat_orig = msg.pose.pose.orientation # converting the quaternion to euler angles so I can get the yaw
        (roll, pitch, yaw) = Rotation.from_quat(
            [quat_orig.x, quat_orig.y, quat_orig.z, quat_orig.w]
        ).as_euler('xyz')

        self.pth = yaw
    

    def send_speed(self, linear_speed: float, angular_speed: float): 
        '''
        Sends speed to the /cmd_vel topic, which runs the turtlebot motors.
        :param linear_speed  [float] [m/s]   The forward linear speed.
        :param angular_speed [float] [rad/s] The angular speed for rotating around the body center.
        '''

        # TODO: publish the message, 
        # hint: remember what message type the topic '/cmd_vel' expects

        # Create twist message
        msg_cmd_vel = TwistStamped()

        # Linear velocity
        msg_cmd_vel.twist.linear.x = float(linear_speed)
        msg_cmd_vel.twist.linear.y = 0.0
        msg_cmd_vel.twist.linear.z = 0.0

        # Angular velocity
        msg_cmd_vel.twist.angular.x = 0.0
        msg_cmd_vel.twist.angular.y = 0.0
        msg_cmd_vel.twist.angular.z = float(angular_speed)

        self.previous_linear_speed = float(linear_speed)
        self.previous_angular_speed = float(angular_speed)
        
        # Send command
        self.publisher_.publish(msg_cmd_vel)

    def _profile_linear_speed(
        self,
        desired_speed: float,
        dt: float,
    ) -> float:
        """Limit linear acceleration without slowing for waypoint distance."""
        maximum_change = self.max_linear_acceleration * dt
        minimum_speed = max(
            0.0,
            self.previous_linear_speed - maximum_change,
        )
        maximum_speed = min(
            self.max_linear_speed,
            self.previous_linear_speed + maximum_change,
        )
        return max(minimum_speed, min(maximum_speed, desired_speed))

    def _profile_angular_speed(
        self,
        desired_speed: float,
        dt: float,
    ) -> float:
        """Limit angular acceleration to prevent abrupt steering commands."""
        maximum_change = self.max_angular_acceleration * dt
        minimum_speed = self.previous_angular_speed - maximum_change
        maximum_speed = self.previous_angular_speed + maximum_change
        return max(minimum_speed, min(maximum_speed, desired_speed))

    # Recalculate turning and driving corrections from odometry each timer tick.

    def navigate(self, target_x: float, target_y: float):

        # waiting until a goal is given
        if target_x is None or target_y is None:
            return

        dx = target_x - self.px
        dy = target_y - self.py

        # A wider arrival radius at intermediate waypoints prevents the robot
        # from circling a corner it has already passed.
        is_final_target = not self.path_queue
        tolerance = 0.04 if is_final_target else 0.08
        distance_error = math.hypot(dx, dy)

        # Stop at every waypoint before selecting and aligning to the next one.
        if distance_error <= tolerance:
            self.send_speed(0.0, 0.0)
            self._start_next_path_pose()
            return

        # Use ROS time so PID timing follows the simulation clock too.
        now = self.get_clock().now().nanoseconds
        dt = self.control_period
        if self._last_pid_time is not None:
            dt = (now - self._last_pid_time) / 1e9
            if dt <= 0.0 or dt > 5 * self.control_period:
                self._reset_pid()
                dt = self.control_period
        self._last_pid_time = now

        # converting the target position to be relative to the robot
        x_r = dx * math.cos(self.pth) + dy * math.sin(self.pth)
        y_r = -dx * math.sin(self.pth) + dy * math.cos(self.pth)
        angle_error = math.atan2(y_r, x_r)

        # A target far behind the robot requires another turn before driving.
        if abs(angle_error) > math.radians(110.0):
            self.driving_started = False

        angular_speed = self.angular_pid.update(angle_error, dt)
        angular_speed = self._profile_angular_speed(angular_speed, dt)

        # Align initially, or after a large heading error. Once driving starts,
        # keep correcting smaller heading errors without stopping to realign.
        if not self.driving_started and abs(angle_error) > 0.08:
            self.linear_pid.reset()
            self.send_speed(0.0, angular_speed)
            return

        self.driving_started = True
        linear_speed = self.linear_pid.update(distance_error, dt)
        linear_speed = self._profile_linear_speed(
            linear_speed,
            dt,
        )

        self.send_speed(linear_speed, angular_speed)

    def go_to(self, msg: PoseStamped):
        '''
        Sets a single goal for timer-driven PID navigation.
        :param msg [PoseStamped] The target or "goal" pose.
        '''

        msg = self._pose_in_odom(msg)
        if msg is None:
            self.navigation_active = False
            self._publish_status('FAILED')
            return

        # A single goal preempts both the active path pose and the queued poses.
        self.send_speed(0.0, 0.0)
        self.path_queue.clear()
        self._reset_pid()
        self.driving_started = False
        self.target_x = msg.pose.position.x
        self.target_y = msg.pose.position.y
        self.navigation_active = True
        self._publish_status('NAVIGATING')

    def _pose_in_odom(self, pose: PoseStamped):
        """Return a pose in odom, or None when its transform is unavailable."""
        if not pose.header.frame_id:
            pose.header.frame_id = 'odom'

        if pose.header.frame_id == 'odom':
            return pose

        try:
            return self._tf_buffer.transform(
                pose, 'odom', timeout=Duration(seconds=0.2)
            )
        except TransformException as error:
            self.get_logger().warning(
                f"Could not transform path pose from "
                f"'{pose.header.frame_id}' to 'odom': {error}"
            )
            return None

    def _start_next_path_pose(self):
        """Transform the next waypoint using the latest TF, or become idle."""
        self._reset_pid()
        self.driving_started = False
        self.target_x = None
        self.target_y = None
        if self.path_queue:
            pose = self.path_queue.popleft()
            # A zero timestamp requests the latest transform, not the one
            # recorded when the path was generated.
            pose.header.stamp.sec = 0
            pose.header.stamp.nanosec = 0
            pose = self._pose_in_odom(pose)
            if pose is None:
                self.send_speed(0.0, 0.0)
                self.path_queue.clear()
                self.navigation_active = False
                self._publish_status('FAILED')
                self.get_logger().warning(
                    'Stopped path: could not transform the next waypoint'
                )
                return

            self.target_x = pose.pose.position.x
            self.target_y = pose.pose.position.y
        elif self.navigation_active:
            self.navigation_active = False
            self._publish_status('SUCCEEDED')
    
    def handle_path(self, path: Path):
        '''
        A callback function that handles iterating through a path.
        :param path [Path] The path that the robot will drive.
        '''

        new_path = deque()

        for source_pose in path.poses:
            # Pose headers are sometimes left empty; Path.header then defines
            # the coordinate frame for every pose in the path.
            pose = deepcopy(source_pose)
            if not pose.header.frame_id:
                pose.header.frame_id = path.header.frame_id

            # Keep each waypoint in its source frame until it becomes active.
            new_path.append(pose)

        # Replace the queue atomically. This also interrupts the active goal.
        self.send_speed(0.0, 0.0)
        self.path_queue = new_path
        self.get_logger().info(
            f'Accepted new path with {len(path.poses)} waypoint(s)'
        )
        if new_path:
            self.navigation_active = True
            self._publish_status('NAVIGATING')
        else:
            self.navigation_active = False
            # Repeat FAILED for each rejected plan so the manager can retry.
            self._publish_status('FAILED', force=True)
        self._start_next_path_pose()


def main(args=None):
    rclpy.init(args=args)

    # TODO: add node, should also be looking at executors...
    controller = Controller()

    try:
        # TODO: spin the executor
        rclpy.spin(controller)
    except KeyboardInterrupt: # when 'ctrl + C' is pressed
        pass  # delete this before you run your code

    # TODO: shutdown() and destroy_node()
    controller.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
