#!/usr/bin/env python3

"""Select reachable exploration goals near frontier clusters."""

from collections import deque
import math

import cv2 as cv
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener


class FrontierExplorer(Node):
    def __init__(self):
        super().__init__('frontier_explorer')

        # this make sure that the robot is not going after random noise and go towards actual frontiers
        self.declare_parameter('minimum_frontier_size', 5)
        # this make sure that the robot choose a non risky cell to explore, not a risky one that makes them go into inflated cells
        self.declare_parameter('risk_weight', 2.0)
        self.declare_parameter('minimum_goal_distance', 5)
        self.declare_parameter('robot_region_radius', 25)
        self.declare_parameter('frontier_padding', 5)
        self.minimum_frontier_size = int(
            self.get_parameter('minimum_frontier_size').value
        )
        self.risk_weight = float(self.get_parameter('risk_weight').value)
        self.minimum_goal_distance = int(
            self.get_parameter('minimum_goal_distance').value
        )
        self.robot_region_radius = int(
            self.get_parameter('robot_region_radius').value
        )
        self.frontier_padding = int(
            self.get_parameter('frontier_padding').value
        )
        if self.minimum_frontier_size < 1:
            raise ValueError('minimum_frontier_size must be at least 1')
        if self.risk_weight < 0.0:
            raise ValueError('risk_weight cannot be negative')
        if self.minimum_goal_distance < 1:
            raise ValueError('minimum_goal_distance must be at least 1')
        if self.robot_region_radius < 1:
            raise ValueError('robot_region_radius must be at least 1')
        if self.frontier_padding < 0:
            raise ValueError('frontier_padding cannot be negative')
        if self.minimum_goal_distance > self.robot_region_radius:
            raise ValueError(
                'minimum_goal_distance cannot exceed robot_region_radius'
            )

        # SLAM publishes the map with transient-local durability. Matching that
        # policy lets this node receive the newest map even when it starts late.
        map_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        # Latest grids used to choose the next exploration goal.
        self.latest_map: OccupancyGrid | None = None
        self.latest_frontier_map: OccupancyGrid | None = None
        self.latest_risk_map: OccupancyGrid | None = None
        self.frontier_grid: np.ndarray | None = None
        self.risk_grid: np.ndarray | None = None
        self.frontier_clusters: list[list[tuple[int, int]]] = []
        self.detected_frontier_cells = 0
        self.robot_cell: tuple[int, int] | None = None
        self._received_topics: set[str] = set()
        self._tf_warning_logged = False

        # Raw SLAM map.
        self.map_subscription = self.create_subscription(
            OccupancyGrid,
            '/map',
            self.handle_map,
            map_qos,
        )
        # Candidate cells beside unknown space.
        self.frontier_map_subscription = self.create_subscription(
            OccupancyGrid,
            '/map/frontiers',
            self.handle_frontier_map,
            map_qos,
        )
        # Obstacle and unknown-space clearance costs.
        self.risk_map_subscription = self.create_subscription(
            OccupancyGrid,
            '/map/risk',
            self.handle_risk_map,
            map_qos,
        )

        # Send selected goals to the path planner on request.
        self.goal_publisher = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.select_frontier_service = self.create_service(
            Trigger, '/select_frontier', self.handle_select_frontier
        )

        # Locate the robot only when a new frontier is requested.
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

    def handle_map(self, message: OccupancyGrid):
        """Store the newest occupancy grid for frontier selection."""
        self.latest_map = message
        self._log_first_message('/map', message)

    def handle_frontier_map(self, message: OccupancyGrid):
        """Convert the frontier map and group connected frontier cells."""
        self.latest_frontier_map = message
        self._log_first_message('/map/frontiers', message)
        expected_size = message.info.width * message.info.height
        if len(message.data) != expected_size:
            self.get_logger().warning('Ignoring frontier map with invalid size')
            return

        # Change the frontier message into array grid so that it's usable
        self.frontier_grid = np.asarray(message.data, dtype=np.int8).reshape(
            message.info.height,
            message.info.width,
        )

        # Find clusters and reject small groups caused by map noise.
        clusters = self.find_frontier_clusters(self.frontier_grid)

        # reduce the clusters to clusters with size >= minimum size
        self.detected_frontier_cells = sum(len(cluster) for cluster in clusters)
        self.frontier_clusters = [
            cluster for cluster in clusters
            if len(cluster) >= self.minimum_frontier_size
        ]

    def handle_risk_map(self, message: OccupancyGrid):
        """Convert the planner's risk map into a 2D grid."""
        expected_size = message.info.width * message.info.height
        if len(message.data) != expected_size:
            self.get_logger().warning('Ignoring risk map with invalid size')
            return

        self.latest_risk_map = message
        self.risk_grid = np.asarray(message.data, dtype=np.int8).reshape(
            message.info.height,
            message.info.width,
        )
        self._log_first_message('/map/risk', message)

    def update_robot_cell(self) -> bool:
        """Get the robot's current cell in the map frame."""
        if self.latest_map is None:
            return False

        try:
            transform = self.tf_buffer.lookup_transform(
                'map', 'base_footprint', Time()
            )
        except TransformException as error:
            if not self._tf_warning_logged:
                self.get_logger().warning(f'Cannot locate robot in map: {error}')
                self._tf_warning_logged = True
            return False

        self._tf_warning_logged = False
        map_info = self.latest_map.info
        world_x = transform.transform.translation.x
        world_y = transform.transform.translation.y
        grid_x = math.floor(
            (world_x - map_info.origin.position.x) / map_info.resolution
        )
        grid_y = math.floor(
            (world_y - map_info.origin.position.y) / map_info.resolution
        )
        self.robot_cell = (grid_x, grid_y)
        return True

    def handle_select_frontier(self, request, response):
        """Choose and publish the best reachable cell near a frontier group."""
        del request

        # if one of the 3 maps are not available return false
        if (self.latest_map is None or self.latest_frontier_map is None
                or self.latest_risk_map is None or self.frontier_grid is None
                or self.risk_grid is None):
            response.success = False
            response.message = 'Waiting for map data'
            return response

        # if the 3 maps are not up to date. return false
        if not self.maps_match(
            self.latest_map,
            self.latest_frontier_map,
            self.latest_risk_map,
        ):
            response.success = False
            response.message = 'Waiting for matching map updates'
            return response

        # Distinguish no frontiers from clusters rejected as noise.
        if not self.frontier_clusters:
            response.success = False
            if self.detected_frontier_cells == 0:
                response.message = 'No frontier cells remain'
            else:
                response.message = 'All frontier clusters are below minimum size'
            return response

        if not self.update_robot_cell():
            response.success = False
            response.message = 'Robot transform is unavailable'
            return response

        # get the safe grid where the robot can reach
        map_info = self.latest_map.info
        raw_grid = np.asarray(self.latest_map.data, dtype=np.int8).reshape(
            map_info.height,
            map_info.width,
        )
        safe_grid = (
            (raw_grid == 0)
            & (self.risk_grid >= 0)
            & (self.risk_grid < 100)
        )
        robot_distance = self.build_robot_distance_map(
            self.robot_cell,
            safe_grid,
        )
        reachable = np.isfinite(robot_distance)
        if not np.any(reachable):
            response.success = False
            response.message = 'No planner-safe cells are reachable'
            return response

        # get the cluster that is closest to the robot
        selected_cluster = self.select_closest_cluster(
            self.frontier_clusters,
            robot_distance,
            self.frontier_padding,
        )
        if selected_cluster is None:
            response.success = False
            response.message = 'No frontier cluster is reachable'
            return response
        # get the distance for each cell
        frontier_distance = self.build_frontier_distance_map(
            reachable,
            selected_cluster,
            self.frontier_padding,
        )
        goal_cell = self.select_best_reachable_cell(
            reachable,
            frontier_distance,
            self.risk_grid,
            robot_distance,
            self.risk_weight,
            self.minimum_goal_distance,
            self.robot_region_radius,
        )
        if goal_cell is None:
            response.success = False
            response.message = 'No reachable goal exists near the frontier'
            return response

        self.publish_frontier_goal(goal_cell)
        response.success = True
        response.message = f'Selected reachable frontier goal {goal_cell}'
        return response

    # Using BFS to get all the reachable cells from the robot
    @staticmethod
    def build_robot_distance_map(
        robot_cell: tuple[int, int],
        safe_grid: np.ndarray,
    ) -> np.ndarray:
        """Return BFS path distance from the robot through safe cells."""
        height, width = safe_grid.shape
        start_x, start_y = robot_cell
        distance = np.full(safe_grid.shape, np.inf, dtype=np.float32)
        if not (0 <= start_x < width and 0 <= start_y < height):
            return distance

        # The robot may be on a newly changed risk cell; always seed its pose.
        distance[start_y, start_x] = 0.0
        queue = deque([(start_x, start_y)])

        while queue:
            x, y = queue.popleft()
            next_distance = distance[y, x] + 1.0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    neighbor_x = x + dx
                    neighbor_y = y + dy
                    if not (0 <= neighbor_x < width
                            and 0 <= neighbor_y < height):
                        continue
                    if (np.isfinite(distance[neighbor_y, neighbor_x])
                            or not safe_grid[neighbor_y, neighbor_x]):
                        continue

                    # Match A*: diagonal moves cannot cut blocked corners.
                    if dx != 0 and dy != 0:
                        if (not safe_grid[y, neighbor_x]
                                or not safe_grid[neighbor_y, x]):
                            continue

                    distance[neighbor_y, neighbor_x] = next_distance
                    queue.append((neighbor_x, neighbor_y))

        return distance

    @staticmethod
    def select_closest_cluster(
        clusters: list[list[tuple[int, int]]],
        robot_distance: np.ndarray,
        frontier_padding: int,
    ) -> list[tuple[int, int]] | None:
        """Choose the closest cluster using its padded reachable free band."""
        choices = []
        for cluster in clusters:
            padded_frontier = FrontierExplorer.pad_frontier_cluster(
                robot_distance.shape,
                cluster,
                frontier_padding,
            )
            reachable_distances = robot_distance[
                padded_frontier & np.isfinite(robot_distance)
            ]
            cluster_distance = (
                float(np.min(reachable_distances))
                if reachable_distances.size else np.inf
            )
            if np.isfinite(cluster_distance):
                choices.append((cluster_distance, cluster))

        if not choices:
            return None
        return min(choices, key=lambda choice: choice[0])[1]

    @staticmethod
    def select_best_reachable_cell(
        reachable: np.ndarray,
        frontier_distance: np.ndarray,
        risk_grid: np.ndarray,
        robot_distance: np.ndarray,
        risk_weight: float,
        minimum_goal_distance: int,
        robot_region_radius: int,
    ) -> tuple[int, int] | None:
        """Choose a low-risk frontier goal inside the robot's region."""
        best = None

        for y, x in np.argwhere(reachable):
            risk = int(risk_grid[y, x])
            if (risk < 0 or risk >= 100
                    or not np.isfinite(frontier_distance[y, x])):
                continue

            distance_from_robot = robot_distance[y, x]
            if not (minimum_goal_distance <= distance_from_robot
                    <= robot_region_radius):
                continue

            score = (
                frontier_distance[y, x]
                + risk_weight * (risk / 100.0)
            )
            choice = (score, risk, distance_from_robot, int(x), int(y))
            if best is None or choice < best:
                best = choice

        if best is None:
            return None
        return best[3], best[4]

    @staticmethod
    def build_frontier_distance_map(
        reachable: np.ndarray,
        frontier_cluster: list[tuple[int, int]],
        frontier_padding: int,
    ) -> np.ndarray:
        """BFS from reachable free cells in a padded frontier band."""
        height, width = reachable.shape
        distance = np.full(reachable.shape, np.inf, dtype=np.float32)
        queue = deque()

        padded_frontier = FrontierExplorer.pad_frontier_cluster(
            reachable.shape,
            frontier_cluster,
            frontier_padding,
        )
        for y, x in np.argwhere(padded_frontier & reachable):
            distance[y, x] = 0.0
            queue.append((int(x), int(y)))

        while queue:
            x, y = queue.popleft()
            next_distance = distance[y, x] + 1.0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    neighbor_x = x + dx
                    neighbor_y = y + dy
                    if not (0 <= neighbor_x < width
                            and 0 <= neighbor_y < height):
                        continue
                    if not reachable[neighbor_y, neighbor_x]:
                        continue

                    # Do not cross diagonally through a blocked corner.
                    if dx != 0 and dy != 0:
                        if (not reachable[y, neighbor_x]
                                or not reachable[neighbor_y, x]):
                            continue

                    if next_distance < distance[neighbor_y, neighbor_x]:
                        distance[neighbor_y, neighbor_x] = next_distance
                        queue.append((neighbor_x, neighbor_y))

        return distance

    @staticmethod
    def pad_frontier_cluster(
        shape: tuple[int, int],
        frontier_cluster: list[tuple[int, int]],
        padding: int,
    ) -> np.ndarray:
        """Expand a frontier cluster by `padding` grid cells."""
        height, width = shape
        frontier_mask = np.zeros(shape, dtype=np.uint8)
        for x, y in frontier_cluster:
            if 0 <= x < width and 0 <= y < height:
                frontier_mask[y, x] = 1

        if padding == 0:
            return frontier_mask.astype(bool)
        kernel_size = 2 * padding + 1
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        return cv.dilate(frontier_mask, kernel, iterations=1).astype(bool)

    @staticmethod
    def find_frontier_clusters(
        frontier_grid: np.ndarray,
    ) -> list[list[tuple[int, int]]]:
        """Return 8-connected groups of frontier cells."""
        frontier_cells = frontier_grid == 100
        visited = np.zeros(frontier_grid.shape, dtype=bool)
        clusters = []
        height, width = frontier_grid.shape

        for start_y, start_x in np.argwhere(frontier_cells):
            if visited[start_y, start_x]:
                continue

            cluster = []
            queue = deque([(int(start_x), int(start_y))])
            visited[start_y, start_x] = True

            while queue:
                x, y = queue.popleft()
                cluster.append((x, y))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        neighbor_x = x + dx
                        neighbor_y = y + dy
                        if not (0 <= neighbor_x < width
                                and 0 <= neighbor_y < height):
                            continue
                        if (frontier_cells[neighbor_y, neighbor_x]
                                and not visited[neighbor_y, neighbor_x]):
                            visited[neighbor_y, neighbor_x] = True
                            queue.append((neighbor_x, neighbor_y))

            clusters.append(cluster)

        return clusters

    @staticmethod
    def maps_match(*maps: OccupancyGrid) -> bool:
        """Check that map layers describe the same grid snapshot."""
        first = maps[0]
        first_stamp = (first.header.stamp.sec, first.header.stamp.nanosec)
        for message in maps[1:]:
            stamp = (message.header.stamp.sec, message.header.stamp.nanosec)
            if stamp != first_stamp:
                return False
            if (message.info.width != first.info.width
                    or message.info.height != first.info.height
                    or message.info.resolution != first.info.resolution
                    or message.info.origin.position.x
                    != first.info.origin.position.x
                    or message.info.origin.position.y
                    != first.info.origin.position.y):
                return False
        return True

    def publish_frontier_goal(self, candidate: tuple[int, int]):
        """Convert a goal cell to map coordinates and publish it."""
        map_info = self.latest_map.info
        goal = PoseStamped()
        goal.header.frame_id = 'map'
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x = (
            map_info.origin.position.x
            + (candidate[0] + 0.5) * map_info.resolution
        )
        goal.pose.position.y = (
            map_info.origin.position.y
            + (candidate[1] + 0.5) * map_info.resolution
        )
        goal.pose.orientation.w = 1.0
        self.goal_publisher.publish(goal)

    def _log_first_message(self, topic: str, message: OccupancyGrid):
        """Confirm each required map topic once."""
        if topic not in self._received_topics:
            self.get_logger().info(
                f'Received {topic}: '
                f'{message.info.width}x{message.info.height} cells, '
                f'{message.info.resolution:.3f} m/cell'
            )
            self._received_topics.add(topic)


def main(args=None):
    rclpy.init(args=args)
    node = FrontierExplorer()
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
