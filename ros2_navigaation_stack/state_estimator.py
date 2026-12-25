#!/usr/bin/env python3

import math

import rclpy
from geometry_msgs.msg import Pose2D
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float64


class StateEstimatorNode(Node):
    def __init__(self):
        super().__init__("state_estimator")

        # Subscriber (matches 01_data_collector.py sensor QoS)
        self.subscription = self.create_subscription(
            Odometry,
            "/carla/hero/odometry",
            self.odom_callback,
            qos_profile_sensor_data,
        )

        # Publishers (sensor QoS aligned with PurePursuitController)
        self.pose_pub = self.create_publisher(
            Pose2D,
            "/vehicle_state_2d",
            qos_profile_sensor_data,
        )
        self.speed_pub = self.create_publisher(
            Float64,
            "/vehicle_speed",
            qos_profile_sensor_data,
        )

        self.get_logger().info("State Estimator initialized. Waiting for /carla/hero/odometry...")

    @staticmethod
    def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
        """Extract planar yaw (rad, CCW in ROS 2 ENU) from quaternion."""
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        return math.atan2(siny_cosp, cosy_cosp)

    def odom_callback(self, msg: Odometry):
        q = msg.pose.pose.orientation
        yaw = self.yaw_from_quaternion(q.x, q.y, q.z, q.w)

        state_msg = Pose2D()
        state_msg.x = float(msg.pose.pose.position.x)
        state_msg.y = float(msg.pose.pose.position.y)
        state_msg.theta = float(yaw)
        self.pose_pub.publish(state_msg)

        # Forward longitudinal speed in ROS 2 body frame (+X forward)
        speed_msg = Float64()
        speed_msg.data = float(msg.twist.twist.linear.x)
        self.speed_pub.publish(speed_msg)


def main(args=None):
    rclpy.init(args=args)
    node = StateEstimatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down State Estimator...")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()