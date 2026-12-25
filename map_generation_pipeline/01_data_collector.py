#!/usr/bin/env python3

import argparse
import math
import random
import sys
from pathlib import Path

import carla
import rclpy
from carla_msgs.msg import CarlaEgoVehicleControl
from nav_msgs.msg import Odometry
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from geo_utils import (
    RAW_DATA_DIR,
    carla_to_ros_euler_rad,
    carla_to_ros_position,
    ros_to_carla_position,
    save_map_geo_origin,
)


def euler_to_quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """Convert ROS 2 right-handed Euler angles (rad) to quaternion (x, y, z, w)."""
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)

    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy
    return qx, qy, qz, qw


def get_vehicle_blueprint(blueprint_library):
    """Select Lincoln MKZ 2020 with safe fallbacks if unavailable."""
    for pattern in ("vehicle.lincoln.mkz_2020", "vehicle.lincoln.*", "vehicle.*"):
        matches = blueprint_library.filter(pattern)
        if matches:
            bp = matches[0]
            if bp.has_attribute("ros_name"):
                bp.set_attribute("ros_name", "hero")
            if bp.has_attribute("role_name"):
                bp.set_attribute("role_name", "hero")
            return bp
    raise RuntimeError("[ERROR] No vehicle blueprints available in CARLA blueprint library.")


def compute_ros_body_twist(ego_vehicle, transform):
    """Project CARLA world linear/angular velocity into ROS 2 body frame (+X fwd, +Y left, +Z up)."""
    vel = ego_vehicle.get_velocity()
    ang_vel = ego_vehicle.get_angular_velocity()

    fwd = transform.get_forward_vector()
    right = transform.get_right_vector()
    up = transform.get_up_vector()

    vx = vel.x * fwd.x + vel.y * fwd.y + vel.z * fwd.z
    vy = -(vel.x * right.x + vel.y * right.y + vel.z * right.z)
    vz = vel.x * up.x + vel.y * up.y + vel.z * up.z

    # CARLA angular velocity is in deg/s; negate pitch and yaw for right-handed ROS 2 frame
    wx = math.radians(ang_vel.x * fwd.x + ang_vel.y * fwd.y + ang_vel.z * fwd.z)
    wy = -math.radians(ang_vel.x * right.x + ang_vel.y * right.y + ang_vel.z * right.z)
    wz = -math.radians(ang_vel.x * up.x + ang_vel.y * up.y + ang_vel.z * up.z)

    return (vx, vy, vz), (wx, wy, wz)


def get_navigation_spawn_transform(world):
    """Load the generated Lanelet2 centerline, draw debug points, and compute start transform."""
    # Update module path if you rename ros2_navigaation_stack -> ros2_navigation_stack
    from ros2_navigaation_stack.global_planner_path import GlobalPlanner

    planner = GlobalPlanner()
    try:
        centerline = list(planner.centerline_points)
    finally:
        planner.destroy_node()

    if len(centerline) < 2:
        raise RuntimeError(
            "[ERROR] GlobalPlanner produced fewer than 2 centerline points. "
            "Ensure data_and_visuals/phase3_lanelet2_map.osm exists and is valid."
        )

    for pt in centerline:
        cx, cy, cz = ros_to_carla_position(pt[0], pt[1], pt[2])
        loc = carla.Location(x=cx, y=cy, z=cz + 0.5)
        world.debug.draw_point(loc, size=0.1, color=carla.Color(255, 0, 0), life_time=0.0)

    p1, p2 = centerline[0], centerline[1]
    carla_x, carla_y, base_z = ros_to_carla_position(p1[0], p1[1], p1[2])
    carla_z = base_z + 0.5  # Safe clearance above true road surface

    ros_yaw = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    carla_yaw = math.degrees(-ros_yaw)

    return carla.Transform(
        carla.Location(x=carla_x, y=carla_y, z=carla_z),
        carla.Rotation(pitch=0.0, yaw=carla_yaw, roll=0.0),
    )


def get_collection_spawn_transform(world, spawn_index=None):
    """Select a valid CARLA map spawn point for Phase 1 data collection."""
    spawn_points = world.get_map().get_spawn_points()
    if not spawn_points:
        raise RuntimeError("[ERROR] No spawn points found on the current CARLA map.")

    if spawn_index is not None:
        if not (0 <= spawn_index < len(spawn_points)):
            raise ValueError(
                f"spawn-index {spawn_index} out of range (0..{len(spawn_points) - 1})."
            )
        return spawn_points[spawn_index]

    return random.choice(spawn_points)


def parse_args():
    parser = argparse.ArgumentParser(description="CARLA synchronous bridge for collection and navigation.")
    parser.add_argument(
        "--mode",
        choices=("collect", "navigate"),
        required=True,
        help="'collect' drives with autopilot for bag recording; 'navigate' spawns on the HD map for ROS 2 control.",
    )
    parser.add_argument("--host", default="localhost", help="CARLA server host.")
    parser.add_argument("--port", type=int, default=2000, help="CARLA server port.")
    parser.add_argument("--fps", type=float, default=20.0, help="Fixed simulation FPS.")
    parser.add_argument(
        "--spawn-index",
        type=int,
        default=None,
        help="Optional CARLA map spawn point index (collect mode only).",
    )
    parser.add_argument(
        "--manual",
        action="store_true",
        help="Disable CARLA autopilot in collect mode.",
    )
    parser.add_argument(
        "--settle-ticks",
        type=int,
        default=20,
        help="Number of settling ticks after spawning in navigate mode.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # --- ROS 2 INITIALIZATION ---
    rclpy.init()
    ros_node = rclpy.create_node("carla_odometry_publisher")
    odom_publisher = ros_node.create_publisher(
        Odometry, "/carla/hero/odometry", qos_profile_sensor_data
    )

    world = None
    original_settings = None
    traffic_manager = None
    ego_vehicle = None
    sensor_list = []
    actor_list = []

    latest_control = None
    control_rx_count = 0

    def control_cmd_callback(msg: CarlaEgoVehicleControl):
        nonlocal latest_control, control_rx_count
        control = carla.VehicleControl()
        control.throttle = float(msg.throttle)
        control.brake = float(msg.brake)
        control.steer = float(msg.steer)
        control.hand_brake = bool(msg.hand_brake)
        control.reverse = bool(msg.reverse)
        control.manual_gear_shift = bool(msg.manual_gear_shift)
        control.gear = int(msg.gear)
        latest_control = control
        control_rx_count += 1

    if args.mode == "navigate":
        control_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        ros_node.create_subscription(
            CarlaEgoVehicleControl,
            "/carla/hero/vehicle_control_cmd",
            control_cmd_callback,
            control_qos,
        )

    try:
        client = carla.Client(args.host, args.port)
        client.set_timeout(10.0)
        world = client.get_world()

        geo_info = save_map_geo_origin(world.get_map())
        print(f"[INFO] Saved CARLA map geo-origin: {geo_info}")

        # Save original settings and enable synchronous mode
        original_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1.0 / args.fps
        world.apply_settings(settings)

        traffic_manager = client.get_trafficmanager()
        traffic_manager.set_synchronous_mode(True)

        blueprint_library = world.get_blueprint_library()
        vehicle_bp = get_vehicle_blueprint(blueprint_library)

        # Spawn Ego Vehicle based on mode
        if args.mode == "navigate":
            spawn_transform = get_navigation_spawn_transform(world)
            ego_vehicle = world.try_spawn_actor(vehicle_bp, spawn_transform)
            if ego_vehicle is None:
                raise RuntimeError("[ERROR] Failed to spawn vehicle at the first path coordinate.")
        else:
            spawn_transform = get_collection_spawn_transform(world, args.spawn_index)
            ego_vehicle = world.try_spawn_actor(vehicle_bp, spawn_transform)
            if ego_vehicle is None:
                # Try remaining spawn points if the chosen one is occupied
                for fallback_tf in world.get_map().get_spawn_points():
                    ego_vehicle = world.try_spawn_actor(vehicle_bp, fallback_tf)
                    if ego_vehicle is not None:
                        spawn_transform = fallback_tf
                        break
            if ego_vehicle is None:
                raise RuntimeError("[ERROR] Failed to spawn vehicle at any CARLA spawn point.")

        actor_list.append(ego_vehicle)
        world.tick()
        print(f"[INFO] Spawned {vehicle_bp.id} ({args.mode} mode) at {spawn_transform.location}")

        # Spawn 32-Channel LiDAR
        lidar_bp = blueprint_library.find("sensor.lidar.ray_cast")
        lidar_bp.set_attribute("channels", "32")
        lidar_bp.set_attribute("range", "50.0")
        lidar_bp.set_attribute("rotation_frequency", f"{args.fps:.1f}")
        lidar_bp.set_attribute("points_per_second", "100000")
        lidar_bp.set_attribute("ros_name", "lidar")
        lidar_bp.set_attribute("role_name", "lidar")

        lidar_sensor = world.spawn_actor(
            lidar_bp, carla.Transform(carla.Location(x=0.0, y=0.0, z=2.4)), attach_to=ego_vehicle
        )
        sensor_list.append(lidar_sensor)
        lidar_sensor.listen(lambda _data: None)
        if hasattr(lidar_sensor, "enable_for_ros"):
            lidar_sensor.enable_for_ros()
        print("[INFO] Spawned LiDAR with native ROS 2 streaming enabled.")

        # Spawn GNSS Sensor
        gnss_bp = blueprint_library.find("sensor.other.gnss")
        gnss_bp.set_attribute("ros_name", "gnss")
        gnss_bp.set_attribute("role_name", "gnss")

        gnss_sensor = world.spawn_actor(
            gnss_bp, carla.Transform(carla.Location(x=0.0, y=0.0, z=2.4)), attach_to=ego_vehicle
        )
        sensor_list.append(gnss_sensor)
        gnss_sensor.listen(lambda _data: None)
        if hasattr(gnss_sensor, "enable_for_ros"):
            gnss_sensor.enable_for_ros()
        print("[INFO] Spawned GNSS with native ROS 2 streaming enabled.")

        # Configure driving mode
        if args.mode == "collect":
            if not args.manual:
                ego_vehicle.set_autopilot(True, traffic_manager.get_port())
                print("[INFO] Autopilot enabled for data collection.")
            else:
                print("[INFO] Manual collection mode active (autopilot disabled).")
            print(
                f"-> Record a bag in another terminal:\n"
                f"   ros2 bag record -s mcap -o {RAW_DATA_DIR / 'phase1_raw_data'} "
                f"/carla/hero/lidar/point_cloud /carla/hero/gnss /carla/hero/odometry"
            )
        else:
            # Let the vehicle settle onto the road surface before accepting ROS 2 commands
            ego_vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0))
            for _ in range(max(args.settle_ticks, 0)):
                world.tick()
            print("[INFO] Vehicle settled. Awaiting ROS 2 commands on /carla/hero/vehicle_control_cmd.")

        spectator = world.get_spectator()
        print("\n[SUCCESS] Simulation ticking. Odometry is broadcasting on /carla/hero/odometry.")

        # Main Synchronous Tick Loop
        while rclpy.ok():
            world.tick()

            if not ego_vehicle.is_alive:
                print("\n[WARNING] Ego vehicle was destroyed by the server.")
                break

            transform = ego_vehicle.get_transform()
            ros_x, ros_y, ros_z = carla_to_ros_position(
                transform.location.x, transform.location.y, transform.location.z
            )
            roll, pitch, yaw = carla_to_ros_euler_rad(
                transform.rotation.roll, transform.rotation.pitch, transform.rotation.yaw
            )
            qx, qy, qz, qw = euler_to_quaternion(roll, pitch, yaw)
            (vx, vy, vz), (wx, wy, wz) = compute_ros_body_twist(ego_vehicle, transform)

            odom_msg = Odometry()
            odom_msg.header.stamp = ros_node.get_clock().now().to_msg()
            odom_msg.header.frame_id = "map"
            odom_msg.child_frame_id = "hero"

            odom_msg.pose.pose.position.x = ros_x
            odom_msg.pose.pose.position.y = ros_y
            odom_msg.pose.pose.position.z = ros_z

            odom_msg.pose.pose.orientation.x = qx
            odom_msg.pose.pose.orientation.y = qy
            odom_msg.pose.pose.orientation.z = qz
            odom_msg.pose.pose.orientation.w = qw

            odom_msg.twist.twist.linear.x = vx
            odom_msg.twist.twist.linear.y = vy
            odom_msg.twist.twist.linear.z = vz

            odom_msg.twist.twist.angular.x = wx
            odom_msg.twist.twist.angular.y = wy
            odom_msg.twist.twist.angular.z = wz

            odom_publisher.publish(odom_msg)

            # Drain queued ROS control messages and apply only the newest command
            if args.mode == "navigate":
                applied_before = control_rx_count
                for _ in range(20):
                    prev_count = control_rx_count
                    rclpy.spin_once(ros_node, timeout_sec=0.0)
                    if control_rx_count == prev_count:
                        break
                if control_rx_count > applied_before and latest_control is not None:
                    ego_vehicle.apply_control(latest_control)

            # Follow behind the vehicle along its local forward axis
            forward = transform.get_forward_vector()
            cam_location = transform.location - forward * 8.0 + carla.Location(z=6.0)
            spectator.set_transform(
                carla.Transform(
                    cam_location,
                    carla.Rotation(pitch=-20.0, yaw=transform.rotation.yaw, roll=0.0),
                )
            )

    except KeyboardInterrupt:
        print("\n[INFO] Stop requested. Shutting down cleanly...")

    finally:
        if traffic_manager is not None:
            try:
                traffic_manager.set_synchronous_mode(False)
            except Exception as exc:
                print(f"[WARNING] Failed to disable Traffic Manager sync mode: {exc}")

        if world is not None and original_settings is not None:
            try:
                world.apply_settings(original_settings)
            except Exception as exc:
                print(f"[WARNING] Failed to restore CARLA world settings: {exc}")

        for sensor in sensor_list:
            try:
                if sensor.is_alive:
                    sensor.stop()
                    sensor.destroy()
            except Exception as exc:
                print(f"[WARNING] Failed to clean up sensor: {exc}")

        for actor in actor_list:
            try:
                if actor.is_alive:
                    actor.destroy()
            except Exception as exc:
                print(f"[WARNING] Failed to destroy actor: {exc}")

        print("[INFO] Cleanup complete. Sensors and actors destroyed.")

        ros_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()