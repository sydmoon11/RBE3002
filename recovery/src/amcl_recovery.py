#!/usr/bin/env python3

from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState

import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import LaserScan

from std_srvs.srv import Empty

class recoveryAMCL(Node):

    def __init__(self):
        super().__init__('AMCLRecovery')

        self.state_client = self.create_client(GetState, '/amcl/get_state')
        self.update_client = self.create_client(Empty, '/request_nomotion_update')

        # Create a ROS2 subscriber, scan_subscription, to subscribe to the sca; filtered topic
        # Callback upon recieving a scan, and define QOS config
        self.scan_subscription = self.create_subscription(
            LaserScan, '/scan_filtered', self.on_scan, qos_profile_sensor_data)

        # Set the scan timestamp and requested timestamp to none initially
        self.scan_stamp = self.requested_stamp = None
        self.scan_recieved = self.last_update = -float('inf')

        # Service request management variables to avoid blocking
        # Using ROS2 future object to represent the result of a potentially unfinished operation

        # Store the future 
        self.pending = None
        # Store the client that made the asynchronous future request
        self.pending_client = None
        # Store the timestamp of the future
        self.pending_since = 0.0

        # Use the same ROS clock as the manager. With use_sim_time, Gazebo's
        # /clock drives both this timer and the manager's localization window.
        self.timer = self.create_timer(1.0, self.tick)

    def on_scan(self, message):

        # Store the timestamp of the scan
        self.scan_stamp = (message.header.stamp.sec, message.header.stamp.nanosec)

        # Record scan arrival in ROS time for consistent freshness checks.
        self.scan_recieved = self.get_clock().now().nanoseconds / 1e9

        # AMCL recieves the other data through its own subscriptions, so here we only need to record timestamps

    def fresh_scan(self):

        # Ensure fresh scans are being used by throwing away old or repeated scans (return false if old or repeated)

        now = self.get_clock().now().nanoseconds / 1e9
        return (self.scan_stamp != self.requested_stamp
                and 0.0 <= now - self.scan_recieved < 2.0)

    def tick(self):

        # Function is triggered once per ROS second by the node's timer.
        now = self.get_clock().now().nanoseconds / 1e9

        # Check if a future is both pending and is not finished
        if self.pending is not None and not self.pending.done():
            # Check how long we have been awaiting the completion of the future, return if less than two seconds
            if now - self.pending_since < 2.0:
                return
            # Drop a stalled request to avoid system blockage
            self.pending_client.remove_pending_request(self.pending)
            self.pending.cancel()

        # If the scan is both fresh and the service client is ready and the service client update is ready
        if (self.fresh_scan() and self.state_client.service_is_ready()  and self.update_client.service_is_ready()):
            # Check state and decide to update if neccesarry
            self.request(self.state_client, GetState.Request(), self.on_state)

    def request(self, client, message, callback):
        # Helper function
        # Record the client making the most recent request and record its timestamps for timeout handling
        self.pending_client = client
        self.pending_since = self.get_clock().now().nanoseconds / 1e9
        self.pending = client.call_async(message)
        self.pending.add_done_callback(callback)

    def on_state(self, future): 

        # Exit if the lifecycle state request was cancelled
        if future.cancelled():
            return
        
        # Only initiate an update for re-localization
        try:
            now = self.get_clock().now().nanoseconds / 1e9
            # Check for freshness after querey each tick
            # if the state of the future result is active and the scan is fresh and it has been one second since the last update request
            if (future.result().current_state.id == State.PRIMARY_STATE_ACTIVE
                    and self.fresh_scan() and now - self.last_update >= 1.0):
                # Update tracking variables
                self.requested_stamp, self.last_update = self.scan_stamp, now
                # Call our request for a non montion update, where AMCL updates using LiDAR scans but neglects odometry minimums
                self.request(self.update_client, Empty.Request(), self.on_update)

        except Exception as error:
            self.get_logger().warning(f'AMCL state check failure: {error}', throttle_duration_sec = 2.0)

    def on_update(self, future): 

        # Confirm if the request has been completed or if an error emerged during the exchange

        if not future.cancelled(): 
            try: 
                future.result()

            except Exception as error: 
                self.get_logger().warning(f'AMCL update failed: {error}', throttle_duration_sec = 2.0)

def main(args=None):
    rclpy.init(args=args)
    node = recoveryAMCL()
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
