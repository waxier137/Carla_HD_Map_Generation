#!/usr/bin/env python3

import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path as FilePath

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node

PROJECT_ROOT = FilePath(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from geo_utils import LANELET2_MAP, load_map_geo_origin


def resample_polyline(points: np.ndarray, num_samples: int) -> np.ndarray:
    """Resample a 3D polyline to `num_samples` evenly spaced arc-length points."""
    if len(points) < 2 or num_samples < 2:
        return points

    diffs = np.diff(points, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    cum_dist = np.insert(np.cumsum(seg_lengths), 0, 0.0)
    total_len = float(cum_dist[-1])

    if total_len <= 1e-6:
        return np.repeat(points[:1], num_samples, axis=0)

    target_dists = np.linspace(0.0, total_len, num_samples)
    rx = np.interp(target_dists, cum_dist, points[:, 0])
    ry = np.interp(target_dists, cum_dist, points[:, 1])
    rz = np.interp(target_dists, cum_dist, points[:, 2])
    return np.column_stack((rx, ry, rz))


def yaw_to_quaternion(yaw: float) -> tuple[float, float, float, float]:
    """Convert planar yaw (rad) into a quaternion (x, y, z, w)."""
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


class GlobalPlanner(Node):
    def __init__(self, map_file: str | None = None):
        super().__init__("global_planner")

        self.path_pub = self.create_publisher(Path, "/global_plan", 10)
        self.timer = self.create_timer(1.0, self.publish_path)  # 1 Hz

        self.map_file = str(map_file if map_file is not None else LANELET2_MAP)
        self.centerline_points: list[tuple[float, float, float]] = []
        self.global_path = Path()

        self.geo_converter = load_map_geo_origin()
        self.get_logger().info(
            f"Using map geo-origin: lat={self.geo_converter.lat_0}, "
            f"lon={self.geo_converter.lon_0}, alt={self.geo_converter.alt_0}, "
            f"proj={self.geo_converter.projection}"
        )

        self.get_logger().info(f"Initializing Global Planner. Loading map: {self.map_file}")
        self.load_map_and_compute_centerline()

    def load_map_and_compute_centerline(self):
        if not os.path.isfile(self.map_file):
            self.get_logger().error(
                f"Map file '{self.map_file}' not found! Run the offline mapping pipeline first."
            )
            return

        try:
            tree = ET.parse(self.map_file)
            root = tree.getroot()
        except ET.ParseError as exc:
            self.get_logger().error(f"Failed to parse XML: {exc}")
            return

        # 1. Extract all nodes -> {node_id: (x, y, z)} in ROS 2 ENU
        nodes: dict[str, tuple[float, float, float]] = {}
        for node in root.findall("node"):
            node_id = node.get("id")
            if node_id is None:
                continue

            lon_deg = float(node.get("lon", 0.0))
            lat_deg = float(node.get("lat", 0.0))

            ele = 0.0
            for tag in node.findall("tag"):
                if tag.get("k") == "ele":
                    ele = float(tag.get("v", 0.0))
                    break
            else:
                if node.get("ele") is not None:
                    ele = float(node.get("ele"))

            x, y, z = self.geo_converter.geo_to_enu(lat_deg, lon_deg, ele)
            nodes[node_id] = (x, y, z)

        # 2. Extract all ways -> {way_id: [node_id_1, node_id_2, ...]}
        ways: dict[str, list[str]] = {}
        for way in root.findall("way"):
            way_id = way.get("id")
            if way_id is not None:
                ways[way_id] = [nd.get("ref") for nd in way.findall("nd") if nd.get("ref") is not None]

        # 3. Find the lanelet relation and extract left/right ways
        left_way_id = None
        right_way_id = None
        for rel in root.findall("relation"):
            is_lanelet = any(
                tag.get("k") == "type" and tag.get("v") == "lanelet"
                for tag in rel.findall("tag")
            )
            if is_lanelet:
                for member in rel.findall("member"):
                    if member.get("type") == "way":
                        if member.get("role") == "left":
                            left_way_id = member.get("ref")
                        elif member.get("role") == "right":
                            right_way_id = member.get("ref")
                break

        if not left_way_id or not right_way_id:
            self.get_logger().error("Could not find a valid lanelet relation with both 'left' and 'right' roles.")
            return

        left_pts = np.array(
            [nodes[nid] for nid in ways.get(left_way_id, []) if nid in nodes],
            dtype=np.float64,
        )
        right_pts = np.array(
            [nodes[nid] for nid in ways.get(right_way_id, []) if nid in nodes],
            dtype=np.float64,
        )

        if len(left_pts) < 2 or len(right_pts) < 2:
            self.get_logger().error("Left or right way has fewer than 2 valid nodes.")
            return

        # 4. Pair left & right boundaries by normalized arc length (handles unequal node counts)
        num_samples = max(len(left_pts), len(right_pts))
        left_resampled = resample_polyline(left_pts, num_samples)
        right_resampled = resample_polyline(right_pts, num_samples)
        centerline = 0.5 * (left_resampled + right_resampled)

        self.centerline_points = [
            (float(pt[0]), float(pt[1]), float(pt[2])) for pt in centerline
        ]
        self.get_logger().info(
            f"Successfully loaded map and generated {len(self.centerline_points)} centerline waypoints."
        )

        # 5. Pre-construct static Path message with tangent yaw orientations
        self.global_path = Path()
        self.global_path.header.frame_id = "map"

        n = len(self.centerline_points)
        for i, (x, y, z) in enumerate(self.centerline_points):
            if i < n - 1:
                nx, ny, _ = self.centerline_points[i + 1]
                yaw = math.atan2(ny - y, nx - x)
            else:
                px, py, _ = self.centerline_points[i - 1]
                yaw = math.atan2(y - py, x - px)

            qx, qy, qz, qw = yaw_to_quaternion(yaw)

            pose = PoseStamped()
            pose.header.frame_id = "map"
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.position.z = z
            pose.pose.orientation.x = qx
            pose.pose.orientation.y = qy
            pose.pose.orientation.z = qz
            pose.pose.orientation.w = qw
            self.global_path.poses.append(pose)

    def publish_path(self):
        if not self.global_path.poses:
            return

        current_time = self.get_clock().now().to_msg()
        self.global_path.header.stamp = current_time
        for pose in self.global_path.poses:
            pose.header.stamp = current_time

        self.path_pub.publish(self.global_path)


def main(args=None):
    rclpy.init(args=args)
    node = GlobalPlanner()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Keyboard interrupt, shutting down Global Planner.")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()