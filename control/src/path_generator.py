#!/usr/bin/env python3

import rclpy

from typing import Tuple, List
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path


class PathGenerator(Node):
    def __init__(self, px, py, pth, frame):
        super().__init__('path_generator')

        self.px = px
        self.py = py
        self.pth = pth
        self.frame = frame

        self.send_path = self.create_publisher(
            Path, '/nav_path', 10
        )

        # Wait for a subscriber before publishing the path.
        self.publish_timer = self.create_timer(
            0.1, self.publish_when_ready
        )

        self.get_logger().info(
            'Path generator started; waiting for a subscriber'
        )

    def publish_when_ready(self):
        if self.send_path.get_subscription_count() == 0:
            return

        self.generate_path()

        # Publish only once so the controller's path is not reset.
        self.publish_timer.cancel()

    def convert_to_nav_msg(self, path: List[Tuple]):
        path_message = Path()
        stamp = self.get_clock().now().to_msg()

        path_message.header.stamp = stamp
        path_message.header.frame_id = self.frame

        for position in path:
            pose_message = PoseStamped()
            pose_message.header.stamp = stamp
            pose_message.header.frame_id = self.frame

            pose_message.pose.position.x = float(position[0])
            pose_message.pose.position.y = float(position[1])
            pose_message.pose.orientation.w = 1.0

            path_message.poses.append(pose_message)

        return path_message

    def generate_path(self):
        path_array = [
            (0.0, 0.0),
            (0.03, 0.0),
            (0.06, 0.0),
            (0.09, 0.03),
            (0.12, 0.06),
            (0.15, 0.06),
            (0.18, 0.06),
            (0.21, 0.06),
            (0.24, 0.06),
            (0.24, 0.06),
            (0.27, 0.03),
            (0.30, 0.0),
            (0.33, 0.0),
            (0.36, 0.0),
            (0.36, -0.03),
            (0.36, -0.06),
            (0.36, -0.09),
            (0.36, -0.12),
            (0.36, -0.15),
            (0.36, -0.18),
            (0.36, -0.21),
            (0.36, -0.24),
            (0.36, -0.27),
            (0.36, -0.30),
        ]

        path_message = self.convert_to_nav_msg(path_array)
        self.send_path.publish(path_message)

        self.get_logger().info(
            f'Published path with {len(path_array)} waypoints'
        )


def main(args=None):
    rclpy.init(args=args)
    node = PathGenerator(0, 0, 0, 'odom')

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