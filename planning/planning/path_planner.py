#!/usr/bin/env python3
# Planner flow: /map -> inflate obstacles -> calculate clearance -> A* search
# -> simplify the route -> return/publish a nav_msgs/Path.
# Coordinates are (x, y), but NumPy grids are indexed [y, x]. Grid coordinates
# and clearance use cells; ROS pose positions use meters in a named TF frame.
# Search states include position and one of eight heading directions.
from __future__ import annotations
from typing import List, Tuple
import numpy.typing as npt

from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile

import numpy as np
import math
import rclpy
from geometry_msgs.msg import Point, PointStamped, PoseStamped
from  nav_msgs.msg import OccupancyGrid, Path, MapMetaData, GridCells
from nav_msgs.srv import GetPlan
import cv2 as cv
from priority_queue import PriorityQueue 
from rclpy.time import Time
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener

# Registers geometry-message conversions so the TF buffer can transform poses.
import tf2_geometry_msgs

# Each search node stores one cell, its predecessor, and the cost to reach it.
class GraphNode():
    def __init__(self,pose,parent,cost):
        self.pose = pose
        self.parent = parent
        self.cost = cost

    def __eq__(self, other):
        return self.pose == other.pose

    def __lt__(self,other):

        # Break ties when heap entries have equal priorities. The queue's
        # numeric priority, rather than this comparison, ranks different costs.
        return id(self) < id(other)


class PathPlanner(Node):
    def __init__(self):
        # INDIVIDUAL 

        # Initialize the node and call it "path_planner"

        super().__init__('path_planner')

        # Search logging: 'path' reports a successful route; 'node' logs/draws
        # every expanded cell; 'interval' does so every draw_every_n_nodes cells.
        # The final visited-cell display includes any incomplete last batch.
        self.declare_parameter('print_mode', 'path')
        self.declare_parameter('draw_every_n_nodes', 100)
        self.print_mode = self.get_parameter('print_mode').value
        # Accept old launch settings, but draw by node count now.
        if self.print_mode == 'cost_so_far':
            self.print_mode = 'interval'
        if self.print_mode not in ('path', 'interval', 'node'):
            raise ValueError('print_mode must be path, interval, or node')
        self.draw_every_n_nodes = int(self.get_parameter('draw_every_n_nodes').value)
        if self.draw_every_n_nodes < 1:
            raise ValueError('draw_every_n_nodes must be at least 1')

        # Transient Local policy allows late joining subscribers to recieve previous messages from a publisher 
        # Useful when data is not frequently refreshed or published

        qos_map_policy = QoSProfile(
            depth = 10, 
            durability = DurabilityPolicy.TRANSIENT_LOCAL
        )

        # Subscribe to the map topic
        # Process each incoming occupancy grid before accepting it for planning.

        self.map_subscriber = self.create_subscription(
            OccupancyGrid,
            '/map', 
            self.handle_map,
            qos_map_policy
        )

        # Subscribe to the clicked_point topic
        # RViz's Publish Point tool checks whether a cell is safe

        self.clicked_point_subscriber = self.create_subscription(
            PointStamped,
            '/clicked_point',
            self.handle_clicked_point,
            10
        )

        # Create a new publisher for '/map/safe' that publishes a message of type OccupancyGrid
        # This is the blocked/free map

        self.map_safe_publisher = self.create_publisher(
            # ROS2 message type that contains /map
            OccupancyGrid,
            # Topic which we will publish the processed map to
            '/map/safe',
            # QoS depth
            qos_map_policy
        )

        # Create other publishers with varying message types (GridCells, etc) for visualizing data in Rviz
        # RViz can show the explored cells and the route as separate layers.
        self.visited_publisher = self.create_publisher(GridCells, '/path_planner/visited', 10)
        self.risk_map_publisher = self.create_publisher(
            OccupancyGrid, '/map/risk', qos_map_policy
        )
        self.frontiers_map_publisher = self.create_publisher(
            OccupancyGrid, '/map/frontiers', qos_map_policy
        )
        self.path_publisher = self.create_publisher(Path, '/nav_path', 10)
        # A topic goal plans from the robot's current position obtained from TF.
        self.goal_subscription = self.create_subscription(
            PoseStamped, '/goal_pose', self.handle_goal, 10
        )

        # Create service to process GetPlan service requests
        # Service clients supply both start and goal, and receive the new path
        # in the response. handle_goal() also calls this planning callback.
        self.plan_service = self.create_service(
            GetPlan,
            'request_plan',
            self.plan_path,
        )

        self.get_logger().info("path planner node initalized!")

        # Start with no usable map. Only cells whose value is exactly 0 are
        # traversable; occupied, partially occupied, and unknown cells are blocked.
        self.map = np.zeros((0,0), dtype=np.int32)
        self.map_info: MapMetaData | None = None
        self.padding_distance = 0.05
        self.obstacle_distance = np.zeros((0, 0), dtype=np.float32)
        self.obstacle_cost_weight = 8.0  # n in n / distance; keep nonnegative.

        # Setup TF Buffer and listener
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)


    @staticmethod
    def obstacle_expansion(original_map:npt.NDArray[np.int32], padding:int):
        """
        Expand obstacles where floored Euclidean distance is at most padding.
        :param original_map     ndarray     Map of obstacles
        :param padding          int         Number of cells from obstacle to consider unsafe
        :return                 ndarray     Map of safe configuration space.
        """
        # INDIVIDUAL

        # Inflate occupied cells, but not unknown cells (-1).
        obstacle_cells = (original_map > 0).astype(np.uint8)

        # Include offsets whose Euclidean distance, rounded down to whole grid
        # cells, is within the padding threshold. This trims distant corners.
        y_offsets, x_offsets = np.ogrid[-padding:padding + 1, -padding:padding + 1]
        kernel = (np.floor(np.hypot(x_offsets, y_offsets)) <= padding).astype(np.uint8)

        # Dilation spreads each obstacle across the kernel's footprint. This
        # creates a safety buffer that A* must stay outside, even for diagonals.

        expanded = cv.dilate(obstacle_cells, kernel, iterations = 1)

        # Store processed original map as a safe map

        safe_map = original_map.copy()

        # Keep unknown cells marked -1 while blocking inflated known cells.
        inflated_known_cells = (expanded > 0) & (original_map != -1)
        safe_map[inflated_known_cells] = 100

        return safe_map

    def handle_clicked_point(self, message): 
        
        # Convert world points to grid 
        grid_x, grid_y = self.world_to_grid(self.map_info, message.point)
        self.get_logger().info(f"grid x: {grid_x}, grid y: {grid_y}")

        # Test the inflated map, so obstacle padding also reports UNSAFE.
        if self.is_safe(grid_x, grid_y): 
            self.get_logger().info("SAFE")
        else:
            self.get_logger().warn("UNSAFE")

    def is_safe(self, x, y):

        width = self.map_info.width

        height = self.map_info.height

        # Reject positions outside the grid before indexing the NumPy array.
        if not (0 <= x < width and 0 <= y < height):
            
            return False

        # A cell is walkable only if inflation left it completely free.
        return self.map[y, x] == 0


    def handle_map(self, map:OccupancyGrid):
        """
        Recieve raw map, convert to numpy array, expand obstacles.
        Save safe map and republish. 
        :param map      OccupancyGrid   The current map.
        """
        self.get_logger().info("map received")

        # OccupancyGrid.data is flattened row by row, with x changing fastest.
        # Reshape to [height, width] so a cell is accessed with [y, x].
        original_map = np.asarray(map.data, dtype = np.int32).reshape((map.info.height, map.info.width))


        # Round metric padding up to a whole-cell threshold. The inflation
        # kernel compares floored Euclidean cell distances with that threshold.
        padding = math.ceil(self.padding_distance / map.info.resolution)

        # The inflated map enforces a hard safety boundary. The distance map
        # adds a softer preference for routes farther away from that boundary.
        safe_map = self.obstacle_expansion(original_map, padding)

        self.map = safe_map
        self.map_info = map.info
        # Compute clearance once per map update and reuse it throughout A*.
        self.obstacle_distance = self.build_obstacle_distance_map(safe_map)

        safe_map_message = OccupancyGrid()
        # Preserve the frame, origin, and resolution so RViz places the inflated
        # map at the same location as the original. Flatten back to ROS's layout.
        safe_map_message.header = map.header
        safe_map_message.info = self.map_info
        safe_map_message.data = safe_map.astype(np.int8).ravel().tolist()

        self.map_safe_publisher.publish(safe_map_message)

        self.publish_frontiers_map(map, original_map)
        self.publish_risk_map(map)

    def publish_frontiers_map(
        self,
        map_message: OccupancyGrid,
        original_map: npt.NDArray[np.int32],
    ):
        """Publish known-free cells that border unknown map cells."""

        # A frontier is known free space bordering at least one unknown cell.
        # Use four-connectivity so diagonal-only contact does not create a
        # frontier that the robot cannot directly cross into.
        unknown = (original_map == -1).astype(np.uint8)
        adjacent_to_unknown = cv.dilate(
            unknown,
            cv.getStructuringElement(cv.MORPH_CROSS, (3, 3)),
            iterations=1,
        ).astype(bool)
        frontiers = np.zeros_like(original_map, dtype=np.int8)
        frontiers[(original_map == 0) & adjacent_to_unknown] = 100

        frontiers_message = OccupancyGrid()
        frontiers_message.header = map_message.header
        frontiers_message.info = map_message.info
        frontiers_message.data = frontiers.ravel().tolist()
        self.frontiers_map_publisher.publish(frontiers_message)

    def publish_risk_map(self, map_message: OccupancyGrid):
        """Publish risk based on floored Euclidean clearance for RViz."""

        # Display-only scale: blocked cells = 100; cells 10 or more
        # grid cells from an obstacle = 0.
        display_range = 10.0
        clearance_display = (
            100.0 - (100.0 / display_range)
            * np.clip(self.obstacle_distance, 0, display_range)
        ).astype(np.int8)

        risk_map_message = OccupancyGrid()
        risk_map_message.header = map_message.header
        risk_map_message.info = map_message.info
        risk_map_message.data = clearance_display.ravel().tolist()

        self.risk_map_publisher.publish(risk_map_message)


    @staticmethod
    def grid_to_world(mapdata: MapMetaData, p: tuple[int, int]) -> Point:
        """
        Transforms a cell coordinate in the occupancy grid into a world coordinate.
        :param mapdata [MapMetaData] The map information.
        :param p [(int, int)] The cell coordinate.
        :return        [Point]         The position in the world.
        """
        x, y = p
        point = Point()
        # +0.5 targets the cell center. Resolution converts cells to meters;
        # the map origin offsets those meters into the world frame. These
        # conversion helpers assume the grid axes align with the map frame.
        point.x = mapdata.origin.position.x + (x + 0.5) * mapdata.resolution
        point.y = mapdata.origin.position.y + (y + 0.5) * mapdata.resolution
        point.z = mapdata.origin.position.z
        return point


        
    @staticmethod
    def world_to_grid(mapdata: MapMetaData, wp: Point) -> tuple[int, int]:
        """
        Transforms a world coordinate into a cell coordinate in the occupancy grid.
        :param mapdata [MapMetaData] The map information.
        :param wp      [Point]         The world coordinate.
        :return        [(int,int)]     The cell position as a tuple.
        """
        # Undo the origin offset and resolution scaling. floor selects the
        # containing cell, including negative indices for points below the origin.
        x = math.floor(
            (wp.x - mapdata.origin.position.x) / mapdata.resolution
        )
        y = math.floor(
            (wp.y - mapdata.origin.position.y) / mapdata.resolution
        )
        return x, y


    @staticmethod
    def euclidean_distance(p1: tuple[float, float], p2: tuple[float, float]) -> float:
        """
        Calculates the Euclidean distance between two points.
        :param p1 [(float, float)] first point.
        :param p2 [(float, float)] second point.
        :return   [float]          distance.
        """
        return math.sqrt((p2[0] - p1[0])**2 +(p2[1] - p1[1])**2)
        

    
    def build_path_message(self, path: list[tuple[int, int, int]]) -> Path:
        """
        Converts the path into world positions and directions.
        """
        # EXTRA CREDIT

        path_message = Path()
        path_message.header.frame_id = 'map'
        path_message.header.stamp = self.get_clock().now().to_msg()

        # An empty Path is also used to clear a previous route and stop motion.
        if self.map_info is None:
            return path_message

        for cell in path:
            x, y, theta = cell

            cell_pose = PoseStamped()
            cell_pose.header = path_message.header

            # Convert the cell into a world position
            cell_pose.pose.position = self.grid_to_world(self.map_info, (x, y))

            # Convert the direction into a quaternion
            angle = theta * (math.pi / 4)
            cell_pose.pose.orientation.z = math.sin(angle / 2)
            cell_pose.pose.orientation.w = math.cos(angle / 2)

            path_message.poses.append(cell_pose)

        return path_message


    @staticmethod
    def build_obstacle_distance_map(safe_map: npt.NDArray[np.int32]):
        """Floored Euclidean distance (cells) to the nearest blocked safe-map cell."""
        # OpenCV measures distance from each nonzero pixel to the nearest zero.
        # Here free cells are 1 and inflated obstacles are 0, so obstacles have
        # zero clearance and neighboring free cells have positive clearance.
        free_cells = (safe_map == 0).astype(np.uint8)
        if np.all(free_cells):
            # No obstacles: infinite clearance means no clearance penalty.
            return np.full(safe_map.shape, np.inf, dtype=np.float32)
        # Use the precise L2 transform before flooring; approximate masks can
        # round a cell into the wrong distance band. Distances use grid cells.
        distances = cv.distanceTransform(free_cells, cv.DIST_L2, cv.DIST_MASK_PRECISE)
        return np.floor(distances)

    def get_edge_cost(self, p1: tuple[int, int], p2: tuple[int, int]) -> float:
        """Base movement cost plus n / clearance at destination p2."""
        base_cost = self.euclidean_distance(p1, p2)

        # Charge clearance risk at the destination cell of a movement.
        x, y = p2
        if not self.is_safe(x, y):
            return math.inf
        distance = float(self.obstacle_distance[y, x])
        if distance <= 0.0:
            return math.inf
        # Larger clearance produces a smaller penalty. With weight 5, a
        # cardinal move costs 6 at clearance 1, but only 2 at clearance 5.
        return base_cost + self.obstacle_cost_weight / distance

    def draw_visited(self,visited):
        """
        Draw set of visited node as GridCells message.
        """
        cells = GridCells()
        cells.cell_width = self.map_info.resolution
        cells.cell_height = self.map_info.resolution
        cells.header.stamp = self.get_clock().now().to_msg()
        cells.header.frame_id = 'map'
        for index in visited:
            # Use each cell's center; slicing keeps only the positional part.
            p = self.grid_to_world(self.map_info,index[:2])            
            cells.cells.append(p)
        self.visited_publisher.publish(cells)

    def build_path(self,final_node: GraphNode):
        """
        Given goal node from search tree, build path from start to goal to get there
        """

        # Parents point toward the start, so first collect goal -> start and
        # then reverse the list into the order the controller should follow.
        current_node = final_node
        path = []
        while current_node is not None:
            path.append(current_node.pose)
            current_node= current_node.parent
        return path[::-1]


    
    def a_star(self, start: tuple[int, int, int], goal: tuple[int, int]) -> list[tuple[int, int, int]]:
        """
        Finds a path using the robot's position and direction.
        """
        # EXTRA CREDIT

        if self.map.size == 0:
            return []

        if not self.is_safe(start[0], start[1]) or not self.is_safe(goal[0], goal[1]):
            return []

        # The frontier holds cells discovered but not yet expanded. The queue
        # pops the lowest priority first: f = g (cost so far) + h (estimate left).
        frontier = PriorityQueue()
        start_node = GraphNode(start, None, 0.0)

        # Estimate how far the robot is from the goal
        dx = abs(goal[0] - start[0])
        dy = abs(goal[1] - start[1])
        start_distance = 1.4 * min(dx, dy) + abs(dx - dy)
        frontier.put(start_node, start_distance)

        # Keep the best node for each state; its cost stores the path cost.
        nodes = {start: start_node}
        visited = set()
        last_draw_count = 0

        while not frontier.empty():
            current_node = frontier.get()
            current = current_node.pose

            # Expand each cell at most once.
            if current in visited:
                continue

            visited.add(current)

            # Show the cells visited by A*
            if (self.print_mode == 'node'
                    or (self.print_mode == 'interval'
                        and len(visited) % self.draw_every_n_nodes == 0)):
                self.draw_visited(visited)
                last_draw_count = len(visited)

            # Check if the robot reached the goal cell
            if current[0] == goal[0] and current[1] == goal[1]:
                path = self.build_path(current_node)
                self.get_logger().info(f"Final path: {path}") #syd is testing to ensure the final path includes it 

                if self.print_mode == 'path':
                    self.get_logger().info(
                        f'Path found: cost={current_node.cost:.3f}, path={path}'
                    )

                if len(visited) != last_draw_count:
                    self.draw_visited(visited)

                return path

            # Check moving forward, turning left, and turning right
            for neighbor in self.neighbors_with_orientation(current):
                if neighbor in visited:
                    continue

                # Turning stays in the same cell
                if neighbor[0] == current[0] and neighbor[1] == current[1]:
                    movement_cost = 1.0
                else:
                    # Keep the risk cost when moving forward
                    movement_cost = self.get_edge_cost(
                        current[:2], neighbor[:2]
                    )

                new_cost = current_node.cost + movement_cost

                if neighbor not in nodes or new_cost < nodes[neighbor].cost:

                    # Distance left to the goal without obstacle cost
                    dx = abs(goal[0] - neighbor[0])
                    dy = abs(goal[1] - neighbor[1])
                    heuristic = 1.4 * min(dx, dy) + abs(dx - dy)

                    priority = new_cost + heuristic

                    neighbor_node = GraphNode(
                        neighbor,
                        current_node,
                        new_cost
                    )
                    nodes[neighbor] = neighbor_node
                    frontier.put(neighbor_node, priority)

        if len(visited) != last_draw_count:
            self.draw_visited(visited)
        return []

    def publish_no_path(self) -> Path:
        """Publish an empty route; the controller must stop on empty poses."""
        message = self.build_path_message([])
        self.path_publisher.publish(message)
        return message

    def plan_path(self, request, response): 
        """
        Plans a path between the current pose and the goal message locations.
        Internally uses A* to plan the optimal path.
        :param request  nav_msgs.srv._get_plan.GetPlan_Request  Start and End Pose for plan
        :param response nav_msgs.srv._get_plan.GetPlan_Response 
        :return         nav_msgs.srv._get_plan.GetPlan_Response     
        """
        # Start with an empty response without publishing a false failure before
        # the search has run. handle_goal() publishes the final result once.
        response.plan = self.build_path_message([])
        if self.map_info is not None:
            self.draw_visited(set())

        map_info = self.map_info
        if map_info is None or self.map.size == 0:
            self.get_logger().error("Cannot plan a path: no map received")
            return response

        # A* needs both poses in one coordinate frame. Empty frame IDs are
        # treated as map; named frames are transformed using the TF buffer.
        try:
            start_pose = request.start
            if start_pose.header.frame_id not in ('', 'map'):
                start_pose = self.tf_buffer.transform(start_pose, 'map')

            goal_pose = request.goal
            if goal_pose.header.frame_id not in ('', 'map'):
                goal_pose = self.tf_buffer.transform(goal_pose, 'map')
        except TransformException as error:
            self.get_logger().error(
                f"Cannot transform plan request into map frame: {error}"
            )
            return response

        
        # Find the start and goal cells
        start_x, start_y = self.world_to_grid(map_info, start_pose.pose.position)
        goal = self.world_to_grid(map_info, goal_pose.pose.position)

        # Get the direction the robot is facing
        q = start_pose.pose.orientation
        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y**2 + q.z**2)
        )

        # Convert the angle into one of eight directions
        theta = round(yaw / (math.pi / 4)) % 8

        start = (start_x, start_y, theta)


        self.get_logger().info(
            f"Planning from cell {start} to cell {goal}"
        )

        # Keep each turn in the path
        cell_path = self.a_star(start, goal)
        # Remove intermediate points on straight runs, while retaining corners
        # and the exact geometric route chosen by A*.
        cell_path = self.optimize_path(cell_path)
        if not cell_path:
            self.get_logger().warning("A* could not find a path")

        # Service callers receive the result here. Topic goals publish this
        # returned path in handle_goal(); service clients can publish it themselves.
        response.plan = self.build_path_message(cell_path)
        return response

    def handle_goal(self, message: PoseStamped):
        if self.map_info is None or self.map.size == 0:
            self.get_logger().warning("Cannot plan goal: no map received")
            self.publish_no_path()
            return
        self.draw_visited(set())

        try:
            # Time() requests the latest available transform. Its translation
            # gives the robot base's position expressed in map coordinates.
            transform = self.tf_buffer.lookup_transform(
                'map', 'base_footprint', Time()
            )
        except TransformException as error:
            self.get_logger().warning(f"Cannot get robot position: {error}")
            self.publish_no_path()
            return

        # Reuse the same service planning flow for a goal received on a topic.
        request = GetPlan.Request()
        request.start.header.frame_id = 'map'
        request.start.pose.position.x = transform.transform.translation.x
        request.start.pose.position.y = transform.transform.translation.y
        request.start.pose.position.z = transform.transform.translation.z
        # Use the robot's actual direction from TF
        request.start.pose.orientation = transform.transform.rotation
        request.goal = message
        response = self.plan_path(request, GetPlan.Response())
        # Publish exactly one result. An empty path explicitly reports failure.
        self.path_publisher.publish(response.plan)

    @staticmethod
    def optimize_path(path: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Remove straight-line waypoints, preserving turns and the chosen route."""
        if len(path) <= 2:
            return path.copy()

        optimized = [path[0]]
        for i in range(1, len(path) - 1):
            previous, current, following = path[i - 1], path[i], path[i + 1]
            incoming = (current[0] - previous[0], current[1] - previous[1])
            outgoing = (following[0] - current[0], following[1] - current[1])
            # Cross product 0 means the segments are collinear. A positive dot
            # product means they continue in the same direction, so the middle
            # point can be removed. Retain turns, reversals, and zero-length steps.
            cross = incoming[0] * outgoing[1] - incoming[1] * outgoing[0]
            dot = incoming[0] * outgoing[0] + incoming[1] * outgoing[1]
            if cross != 0 or dot <= 0:
                optimized.append(current)
        optimized.append(path[-1])
        return optimized


    def neighbors_with_orientation(self,p: tuple[int, int,int]) -> list[tuple[int, int, int]]:
        """
        Returns the safe neighbours for nonholonomic robot with pose x,y,theta.
        :param mapdata [OccupancyGrid] The map information.
        :param p       [(int, int, int)]    The coordinate in the grid.
        :return        [[(int,int, int)]]   A list of walkable 8-neighbors.
        """
        # EXTRA CREDIT
        x, y, theta = p
        neighbors = []

        # Turn left or right while staying in the same cell
        left = (x, y, (theta + 1) % 8)
        right = (x, y, (theta - 1) % 8)

        neighbors.append(left)
        neighbors.append(right)

        # Directions are right, up, left, down
        directions = [
            (1, 0),
            (1, 1),
            (0, 1),
            (-1, 1),
            (-1, 0),
            (-1, -1),
            (0, -1),
            (1, -1)
        ]

        # Find the next cell based on where the robot is facing
        dx, dy = directions[theta]
        next_x = x + dx
        next_y = y + dy

        # Only move into a safe cell
        if self.is_safe(next_x, next_y):

            # Diagonal movements cannot cut through obstacle corners
            if dx != 0 and dy != 0:
                if self.is_safe(x + dx, y) and self.is_safe(x, y + dy):
                    neighbors.append((next_x, next_y, theta))
            else:
                neighbors.append((next_x, next_y, theta))

        return neighbors

def main(args=None):
    rclpy.init(args=args)
    node = PathPlanner()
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
