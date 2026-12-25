#!/usr/bin/env python3

import math

import numpy as np
import rclpy
from carla_msgs.msg import CarlaEgoVehicleControl
from geometry_msgs.msg import Pose2D
from nav_msgs.msg import Path
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import Float64


class PurePursuitController(Node):
    def __init__(self):
        super().__init__("pure_pursuit_controller")

        # --- Vehicle & Controller Parameters ---
        self.wheelbase = 2.9            # L in meters (Lincoln MKZ)
        self.target_speed = 5.0         # m/s
        self.k_p = 0.5                  # Proportional gain for throttle/brake
        self.max_steer_angle = 1.22     # Radians (~70 deg) for CARLA [-1, 1] normalization

        # Speed-adaptive lookahead: L_d = clip(min_lookahead + gain * v, min, max)
        # At 5.0 m/s: 3.5 + 0.3 * 5.0 = 5.0 m
        self.min_lookahead = 3.5
        self.max_lookahead = 8.0
        self.lookahead_gain = 0.3

        # Goal stopping & local search parameters
        self.goal_tolerance = 1.5       # Meters from final waypoint to declare arrival
        self.slowdown_distance = 8.0    # Begin ramping speed down within this distance to goal
        self.search_back = 5
        self.search_ahead = 25
        self.off_track_reset_dist = 10.0

        # --- State Variables ---
        self.path_points: np.ndarray | None = None
        self.path_signature: tuple | None = None
        self.current_pose: np.ndarray | None = None  # [x, y, yaw]
        self.current_speed: float | None = None
        self.last_closest_idx: int | None = None
        self.goal_reached = False

        # --- Subscribers & Publishers ---
        self.path_sub = self.create_subscription(Path, "/global_plan", self.path_callback, 10)
        self.state_sub = self.create_subscription(
            Pose2D, "/vehicle_state_2d", self.pose_callback, qos_profile_sensor_data
        )
        self.speed_sub = self.create_subscription(
            Float64, "/vehicle_speed", self.speed_callback, qos_profile_sensor_data
        )

        control_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.cmd_pub = self.create_publisher(
            CarlaEgoVehicleControl, "/carla/hero/vehicle_control_cmd", control_qos
        )

        # --- Control Loop Timer (20 Hz) ---
        self.timer = self.create_timer(0.05, self.control_loop)
        self.get_logger().info("Pure Pursuit Local Controller Initialized.")

    def path_callback(self, msg: Path):
        """Store incoming Path and ignore identical periodic republishes once goal is reached."""
        if not msg.poses:
            self.get_logger().warn("Received empty path!", throttle_duration_sec=2.0)
            self.path_points = None
            self.path_signature = None
            self.last_closest_idx = None
            return

        points = np.array(
            [[p.pose.position.x, p.pose.position.y] for p in msg.poses],
            dtype=np.float64,
        )
        signature = (
            len(points),
            round(float(points[0, 0]), 2),
            round(float(points[0, 1]), 2),
            round(float(points[-1, 0]), 2),
            round(float(points[-1, 1]), 2),
        )

        # Ignore identical republishes from GlobalPlanner's 1 Hz timer
        if signature == self.path_signature:
            return

        self.path_points = points
        self.path_signature = signature
        self.last_closest_idx = None
        self.goal_reached = False
        self.get_logger().info(f"Accepted new global plan with {len(points)} waypoints.")

    def pose_callback(self, msg: Pose2D):
        self.current_pose = np.array([msg.x, msg.y, msg.theta], dtype=np.float64)

    def speed_callback(self, msg: Float64):
        self.current_speed = float(msg.data)

    def stop_vehicle(self, engage_handbrake: bool = False):
        """Safety fallback / goal hold: zero throttle, full brake, neutral steering."""
        cmd = CarlaEgoVehicleControl()
        cmd.throttle = 0.0
        cmd.brake = 1.0
        cmd.steer = 0.0
        cmd.hand_brake = bool(engage_handbrake)
        cmd.reverse = False
        cmd.manual_gear_shift = False
        self.cmd_pub.publish(cmd)

    def find_closest_index(self, veh_pos: np.ndarray) -> tuple[int, float]:
        """
        Find the nearest waypoint using a local window around the previous index
        to avoid jumping across self-intersecting routes, with global fallback if off-track.
        """
        n = len(self.path_points)
        if self.last_closest_idx is None:
            dists = np.linalg.norm(self.path_points - veh_pos, axis=1)
            idx = int(np.argmin(dists))
            return idx, float(dists[idx])

        start = max(0, self.last_closest_idx - self.search_back)
        end = min(n, self.last_closest_idx + self.search_ahead + 1)
        window_dists = np.linalg.norm(self.path_points[start:end] - veh_pos, axis=1)
        local_offset = int(np.argmin(window_dists))
        idx = start + local_offset
        min_dist = float(window_dists[local_offset])

        if min_dist > self.off_track_reset_dist:
            full_dists = np.linalg.norm(self.path_points - veh_pos, axis=1)
            idx = int(np.argmin(full_dists))
            min_dist = float(full_dists[idx])

        return idx, min_dist

    def control_loop(self):
        """Main 20 Hz control loop for Pure Pursuit steering and P longitudinal control."""
        if self.goal_reached:
            self.stop_vehicle(engage_handbrake=True)
            return

        if self.path_points is None or self.current_pose is None or self.current_speed is None:
            self.stop_vehicle()
            if self.path_points is None:
                self.get_logger().warn("Waiting for /global_plan...", throttle_duration_sec=2.0)
            if self.current_pose is None:
                self.get_logger().warn("Waiting for /vehicle_state_2d...", throttle_duration_sec=2.0)
            if self.current_speed is None:
                self.get_logger().warn("Waiting for /vehicle_speed...", throttle_duration_sec=2.0)
            return

        veh_x, veh_y, veh_yaw = self.current_pose
        veh_pos = np.array([veh_x, veh_y], dtype=np.float64)

        # 1. Localize along the path
        closest_idx, _ = self.find_closest_index(veh_pos)
        self.last_closest_idx = closest_idx

        # 2. Check arrival at the FINAL waypoint (or slight overshoot past it)
        goal_pt = self.path_points[-1]
        dist_to_goal = float(np.linalg.norm(goal_pt - veh_pos))
        goal_dx = goal_pt[0] - veh_x
        goal_dy = goal_pt[1] - veh_y
        goal_local_x = math.cos(veh_yaw) * goal_dx + math.sin(veh_yaw) * goal_dy

        overshot_goal = (closest_idx >= len(self.path_points) - 1) and (goal_local_x <= 0.0)
        if dist_to_goal <= self.goal_tolerance or overshot_goal:
            self.get_logger().info(
                f"End of path reached (dist_to_goal={dist_to_goal:.2f}m). Stopping permanently."
            )
            self.goal_reached = True
            self.stop_vehicle(engage_handbrake=True)
            return

        # 3. Speed-adaptive lookahead point search
        lookahead_dist = float(
            np.clip(
                self.min_lookahead + self.lookahead_gain * max(self.current_speed, 0.0),
                self.min_lookahead,
                self.max_lookahead,
            )
        )

        lookahead_pt = goal_pt
        for i in range(closest_idx, len(self.path_points)):
            if float(np.linalg.norm(self.path_points[i] - veh_pos)) >= lookahead_dist:
                lookahead_pt = self.path_points[i]
                break

        # 4. Transform look-ahead point to ROS 2 vehicle body frame (+X forward, +Y left)
        dx = lookahead_pt[0] - veh_x
        dy = lookahead_pt[1] - veh_y
        local_x = math.cos(veh_yaw) * dx + math.sin(veh_yaw) * dy
        local_y = -math.sin(veh_yaw) * dx + math.cos(veh_yaw) * dy

        # 5. Pure Pursuit steering using ACTUAL distance to the chosen lookahead point
        actual_ld = max(math.hypot(local_x, local_y), 0.5)
        alpha = math.atan2(local_y, local_x)
        delta = math.atan2(2.0 * self.wheelbase * math.sin(alpha), actual_ld)

        steer_norm = float(np.clip(delta / self.max_steer_angle, -1.0, 1.0))

        # 6. Longitudinal P-control with smooth slowdown on final approach
        effective_target_speed = self.target_speed
        if dist_to_goal < self.slowdown_distance:
            scale = max(dist_to_goal / self.slowdown_distance, 0.2)
            effective_target_speed = self.target_speed * scale

        speed_error = effective_target_speed - self.current_speed
        accel_cmd = self.k_p * speed_error

        cmd = CarlaEgoVehicleControl()
        cmd.manual_gear_shift = False
        cmd.reverse = False
        cmd.hand_brake = False

        if accel_cmd >= 0.0:
            cmd.throttle = float(np.clip(accel_cmd, 0.0, 1.0))
            cmd.brake = 0.0
        else:
            cmd.throttle = 0.0
            cmd.brake = float(np.clip(-accel_cmd, 0.0, 1.0))

        # ROS 2 +delta is left (CCW); CARLA +steer is right (CW), so negate
        cmd.steer = -steer_norm
        self.cmd_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = PurePursuitController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down Pure Pursuit Controller...")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()