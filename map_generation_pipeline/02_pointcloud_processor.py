#!/usr/bin/env python3

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from geo_utils import (
    DEFAULT_BAG_PATH,
    MAP_GEO_ORIGIN,
    PHASE2_METADATA,
    ROAD_SURFACE_PCD,
    GeoConverter,
)

LIDAR_TOPIC = "/carla/hero/lidar/point_cloud"
GNSS_TOPIC = "/carla/hero/gnss"

# ROS 2 PointField datatype -> NumPy dtype mapping
POINTFIELD_TO_NP = {
    1: np.int8,
    2: np.uint8,
    3: np.int16,
    4: np.uint16,
    5: np.int32,
    6: np.uint32,
    7: np.float32,
    8: np.float64,
}


def parse_pointcloud2(msg) -> np.ndarray:
    """
    Deserializes a ROS 2 PointCloud2 message into a finite (N, 3) float64 array,
    reading x/y/z offsets and endianness dynamically from msg.fields.
    """
    if msg.point_step <= 0 or not msg.data:
        return np.empty((0, 3), dtype=np.float64)

    field_map = {f.name: f for f in msg.fields}
    if not all(axis in field_map for axis in ("x", "y", "z")):
        raise ValueError(f"PointCloud2 message missing x/y/z fields: {list(field_map.keys())}")

    endian = ">" if msg.is_bigendian else "<"
    names = ["x", "y", "z"]
    formats = []
    offsets = []

    for axis in names:
        field = field_map[axis]
        base_dtype = POINTFIELD_TO_NP.get(field.datatype)
        if base_dtype is None:
            raise ValueError(f"Unsupported PointField datatype {field.datatype} for '{axis}'")
        formats.append(np.dtype(base_dtype).newbyteorder(endian))
        offsets.append(field.offset)

    dt = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": msg.point_step})
    raw_bytes = bytes(msg.data)
    num_points = len(raw_bytes) // msg.point_step
    if num_points == 0:
        return np.empty((0, 3), dtype=np.float64)

    cloud_data = np.frombuffer(raw_bytes[: num_points * msg.point_step], dtype=dt)
    points = np.column_stack((cloud_data["x"], cloud_data["y"], cloud_data["z"])).astype(np.float64)

    finite_mask = np.isfinite(points).all(axis=1)
    return points[finite_mask]


def get_rotation_matrix_z(yaw: float) -> np.ndarray:
    """Returns a 3x3 rotation matrix around the Z axis."""
    cos_y = math.cos(yaw)
    sin_y = math.sin(yaw)
    return np.array(
        [
            [cos_y, -sin_y, 0.0],
            [sin_y, cos_y, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def create_native_reader(bag_path: str):
    """Initialize the native rosbag2_py SequentialReader for MCAP."""
    storage_options = rosbag2_py.StorageOptions(uri=bag_path, storage_id="mcap")
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )
    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)
    return reader


def stamp_to_ns(stamp) -> int:
    """Convert ROS 2 builtin_interfaces/Time to exact integer nanoseconds."""
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def interpolate_gnss(
    target_ns: int,
    gnss_times_ns: np.ndarray,
    gnss_records: list[tuple[int, float, float, float]],
    max_gap_ns: int,
):
    """
    Linearly interpolate (lat, lon, alt) at target_ns from sorted GNSS records.
    Returns None if the nearest GNSS sample exceeds max_gap_ns.
    """
    idx = int(np.searchsorted(gnss_times_ns, target_ns))

    if idx == 0:
        t0, lat0, lon0, alt0 = gnss_records[0]
        return (lat0, lon0, alt0) if abs(target_ns - t0) <= max_gap_ns else None

    if idx >= len(gnss_records):
        t1, lat1, lon1, alt1 = gnss_records[-1]
        return (lat1, lon1, alt1) if abs(target_ns - t1) <= max_gap_ns else None

    t0, lat0, lon0, alt0 = gnss_records[idx - 1]
    t1, lat1, lon1, alt1 = gnss_records[idx]

    if min(abs(target_ns - t0), abs(t1 - target_ns)) > max_gap_ns:
        return None

    if t1 == t0:
        return (lat0, lon0, alt0)

    alpha = (target_ns - t0) / float(t1 - t0)
    lat = lat0 + alpha * (lat1 - lat0)
    lon = lon0 + alpha * (lon1 - lon0)
    alt = alt0 + alpha * (alt1 - alt0)
    return (lat, lon, alt)


def compute_frame_headings(positions_xy: np.ndarray, min_step: float = 0.25) -> np.ndarray:
    """
    Compute robust yaw (rad) for every frame using forward look-ahead (fixing frame-0
    heading corruption) with backward fallback at the end of the trajectory.
    """
    n = len(positions_xy)
    yaws = np.zeros(n, dtype=np.float64)

    for i in range(n):
        found = False
        for j in range(i + 1, n):
            dx = positions_xy[j, 0] - positions_xy[i, 0]
            dy = positions_xy[j, 1] - positions_xy[i, 1]
            if math.hypot(dx, dy) >= min_step:
                yaws[i] = math.atan2(dy, dx)
                found = True
                break

        if not found:
            for j in range(i - 1, -1, -1):
                dx = positions_xy[i, 0] - positions_xy[j, 0]
                dy = positions_xy[i, 1] - positions_xy[j, 1]
                if math.hypot(dx, dy) >= min_step:
                    yaws[i] = math.atan2(dy, dx)
                    found = True
                    break

        if not found and i > 0:
            yaws[i] = yaws[i - 1]

    return yaws


def segment_road_surface(
    frame_clouds: list[np.ndarray],
    voxel_size: float,
    distance_threshold: float,
    chunk_frames: int,
) -> o3d.geometry.PointCloud:
    """
    Downsample and segment the drivable road plane.
    If chunk_frames > 0, runs RANSAC per temporal chunk to handle hills/slopes cleanly.
    """
    if chunk_frames <= 0 or chunk_frames >= len(frame_clouds):
        chunks = [frame_clouds]
    else:
        chunks = [
            frame_clouds[i : i + chunk_frames]
            for i in range(0, len(frame_clouds), chunk_frames)
        ]

    road_segments = []
    for idx, chunk in enumerate(chunks):
        stacked = np.vstack(chunk)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(stacked)
        pcd_down = pcd.voxel_down_sample(voxel_size=voxel_size)

        if len(pcd_down.points) < 3:
            continue

        plane_model, inliers = pcd_down.segment_plane(
            distance_threshold=distance_threshold,
            ransac_n=3,
            num_iterations=1000,
        )
        # Reject near-vertical planes (e.g., building walls dominating a sparse chunk)
        normal_z = abs(plane_model[2])
        if normal_z < 0.85:
            print(f"[WARNING] Chunk {idx + 1}: dominant plane is not horizontal (|nz|={normal_z:.2f}), skipping.")
            continue

        road_part = pcd_down.select_by_index(inliers)
        road_segments.append(np.asarray(road_part.points))
        print(
            f"  Chunk {idx + 1}/{len(chunks)}: kept {len(inliers):,} road points "
            f"(normal_z={plane_model[2]:.3f})"
        )

    if not road_segments:
        raise RuntimeError("RANSAC failed to isolate any horizontal road surface points.")

    combined = o3d.geometry.PointCloud()
    combined.points = o3d.utility.Vector3dVector(np.vstack(road_segments))
    return combined.voxel_down_sample(voxel_size=voxel_size)


def parse_args():
    parser = argparse.ArgumentParser(description="Extract and segment road surface PCD from ROS 2 MCAP bag.")
    parser.add_argument("--bag", default=str(DEFAULT_BAG_PATH), help="Path to input .mcap bag file.")
    parser.add_argument("--skip-frames", type=int, default=100, help="Initial LiDAR frames to skip.")
    parser.add_argument("--max-frames", type=int, default=200, help="Maximum LiDAR frames to extract.")
    parser.add_argument("--voxel-size", type=float, default=0.2, help="Voxel downsampling size (meters).")
    parser.add_argument("--ransac-dist", type=float, default=0.05, help="RANSAC plane distance threshold (meters).")
    parser.add_argument(
        "--ransac-chunk-frames",
        type=int,
        default=40,
        help="Frames per RANSAC chunk to support slopes (0 = single global plane).",
    )
    parser.add_argument(
        "--max-gnss-dt",
        type=float,
        default=0.5,
        help="Max allowed timestamp gap (seconds) between LiDAR and GNSS.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    bag_path = str(args.bag)
    print(f"Opening native ROS 2 bag: {bag_path}")

    # ---------------------------------------------------------
    # PASS 1: Extract all GNSS records (exact integer nanoseconds)
    # ---------------------------------------------------------
    reader = create_native_reader(bag_path)
    topic_types = reader.get_all_topics_and_types()
    type_map = {topic.name: topic.type for topic in topic_types}

    if GNSS_TOPIC not in type_map or LIDAR_TOPIC not in type_map:
        raise ValueError(
            f"Bag missing required topics. Found: {list(type_map.keys())}"
        )

    gnss_msg_type = get_message(type_map[GNSS_TOPIC])
    lidar_msg_type = get_message(type_map[LIDAR_TOPIC])

    gnss_records = []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == GNSS_TOPIC:
            msg = deserialize_message(data, gnss_msg_type)
            gnss_records.append(
                (stamp_to_ns(msg.header.stamp), msg.latitude, msg.longitude, msg.altitude)
            )

    if not gnss_records:
        raise ValueError("No GNSS data found in the bag!")

    gnss_records.sort(key=lambda r: r[0])
    gnss_times_ns = np.array([r[0] for r in gnss_records], dtype=np.int64)
    print(f"Extracted {len(gnss_records)} GNSS frames.")

    projection_type = "carla_mercator"
    if MAP_GEO_ORIGIN.is_file():
        with open(MAP_GEO_ORIGIN, "r", encoding="utf-8") as f:
            projection_type = json.load(f).get("projection", "carla_mercator")
    print(f"Using projection: {projection_type}")

    # ---------------------------------------------------------
    # PASS 2: Extract LiDAR frames & time-sync with GNSS
    # ---------------------------------------------------------
    reader = create_native_reader(bag_path)
    max_gap_ns = int(args.max_gnss_dt * 1_000_000_000)

    extracted_frames = []  # list of (east_m, north_m, alt_m, local_points)
    origin_lat = None
    origin_lon = None
    origin_alt = None
    geo_converter = None

    total_lidar_frames = 0
    skipped_sync = 0

    print("Extracting and time-syncing LiDAR frames...")
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic != LIDAR_TOPIC:
            continue

        total_lidar_frames += 1
        if total_lidar_frames <= args.skip_frames:
            continue
        if len(extracted_frames) >= args.max_frames:
            break

        msg = deserialize_message(data, lidar_msg_type)
        lidar_ns = stamp_to_ns(msg.header.stamp)

        synced = interpolate_gnss(lidar_ns, gnss_times_ns, gnss_records, max_gap_ns)
        if synced is None:
            skipped_sync += 1
            continue

        lat, lon, alt = synced
        if geo_converter is None:
            origin_lat, origin_lon, origin_alt = lat, lon, alt
            geo_converter = GeoConverter(
                origin_lat, origin_lon, alt_0=0.0, projection=projection_type
            )

        east_m, north_m, _ = geo_converter.geo_to_enu(lat, lon, alt)
        local_points = parse_pointcloud2(msg)
        if len(local_points) == 0:
            continue

        extracted_frames.append((east_m, north_m, alt, local_points))

    if not extracted_frames:
        raise RuntimeError(
            "No valid LiDAR frames extracted. Check --skip-frames, --max-gnss-dt, and bag length."
        )

    if skipped_sync:
        print(f"[WARNING] Skipped {skipped_sync} LiDAR frames exceeding max GNSS gap ({args.max_gnss_dt}s).")

    # ---------------------------------------------------------
    # Compute Look-Ahead Headings & Transform Point Clouds
    # ---------------------------------------------------------
    positions_xy = np.array([[f[0], f[1]] for f in extracted_frames], dtype=np.float64)
    yaws = compute_frame_headings(positions_xy, min_step=0.25)

    transformed_clouds = []
    trajectory_path = []

    for idx, (east_m, north_m, alt_m, local_pts) in enumerate(extracted_frames):
        R = get_rotation_matrix_z(yaws[idx])
        translation = np.array([east_m, north_m, alt_m], dtype=np.float64)
        global_pts = (local_pts @ R.T) + translation
        transformed_clouds.append(global_pts)
        trajectory_path.append([float(east_m), float(north_m)])

        if (idx + 1) % 25 == 0 or idx == 0 or idx == len(extracted_frames) - 1:
            print(
                f"Frame {idx + 1}/{len(extracted_frames)}: "
                f"{east_m:.2f}m East, {north_m:.2f}m North, alt={alt_m:.2f}m, "
                f"yaw={math.degrees(yaws[idx]):.1f} deg"
            )

    # ---------------------------------------------------------
    # Downsample & Road Surface Segmentation (Open3D)
    # ---------------------------------------------------------
    total_raw = sum(len(c) for c in transformed_clouds)
    print(f"Total finite raw points gathered: {total_raw:,}")
    print(
        f"Segmenting road surface (voxel={args.voxel_size}m, "
        f"ransac_dist={args.ransac_dist}m, chunk_frames={args.ransac_chunk_frames})..."
    )

    road_surface_cloud = segment_road_surface(
        transformed_clouds,
        voxel_size=args.voxel_size,
        distance_threshold=args.ransac_dist,
        chunk_frames=args.ransac_chunk_frames,
    )

    # ---------------------------------------------------------
    # Export Outputs into data_and_visuals/
    # ---------------------------------------------------------
    ROAD_SURFACE_PCD.parent.mkdir(parents=True, exist_ok=True)
    print(f"Exporting isolated road surface ({len(road_surface_cloud.points):,} points) to {ROAD_SURFACE_PCD}...")
    o3d.io.write_point_cloud(str(ROAD_SURFACE_PCD), road_surface_cloud)

    print(f"Exporting trajectory and origin metadata to {PHASE2_METADATA}...")
    metadata = {
        "origin_lat": float(origin_lat),
        "origin_lon": float(origin_lon),
        "origin_alt": float(origin_alt),
        "projection": projection_type,
        "trajectory": trajectory_path,
    }
    with open(PHASE2_METADATA, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print("Phase 2 pipeline complete.")


if __name__ == "__main__":
    main()