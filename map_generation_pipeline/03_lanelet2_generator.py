#!/usr/bin/env python3

import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.dom import minidom

os.environ["WAYLAND_DISPLAY"] = ""

import matplotlib
matplotlib.use("Agg")  # Headless backend for PNG export on Linux/Windows
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from scipy.interpolate import splev, splprep
from scipy.spatial import Delaunay, cKDTree

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from geo_utils import (
    LANELET2_MAP,
    PHASE2_METADATA,
    ROAD_SURFACE_PCD,
    VERIFICATION_OVERLAY,
    GeoConverter,
)


def deduplicate_consecutive(points: np.ndarray, min_dist: float = 1e-3) -> np.ndarray:
    """Remove consecutive duplicate or near-duplicate points before spline fitting."""
    if len(points) < 2:
        return points
    kept = [points[0]]
    for pt in points[1:]:
        if np.linalg.norm(pt - kept[-1]) >= min_dist:
            kept.append(pt)
    return np.array(kept, dtype=np.float64)


def smooth_boundary_spline(
    points: np.ndarray,
    num_nodes: int,
    smooth_per_point: float = 0.25,
) -> np.ndarray:
    """
    Fits a smooth B-spline through boundary points and evaluates it at exactly
    `num_nodes` evenly spaced parameter values.
    """
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float64)

    clean_pts = deduplicate_consecutive(points)
    if len(clean_pts) < 4:
        return clean_pts

    x, y, z = clean_pts[:, 0], clean_pts[:, 1], clean_pts[:, 2]
    # Scale smoothing factor with point count to avoid over-flattening short/curved roads
    smooth_factor = max(smooth_per_point * len(clean_pts), 1.0)
    k = min(3, len(clean_pts) - 1)

    tck, _ = splprep([x, y, z], s=smooth_factor, k=k)
    u_new = np.linspace(0.0, 1.0, max(int(num_nodes), 2))
    new_x, new_y, new_z = splev(u_new, tck)

    return np.column_stack((new_x, new_y, new_z))


def load_metadata(metadata_file: Path = PHASE2_METADATA):
    """Loads the GNSS anchor, projection type, and driven trajectory."""
    metadata_path = Path(metadata_file)
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"[!] Metadata file '{metadata_path}' missing. Run Phase 2 first."
        )

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return (
        metadata["origin_lat"],
        metadata["origin_lon"],
        metadata.get("projection", "carla_mercator"),
        np.array(metadata["trajectory"], dtype=np.float64),
    )


def extract_alpha_shape_boundary(points: np.ndarray, alpha: float = 2.0) -> np.ndarray:
    """Extracts boundary points of the 2D road footprint using a Delaunay alpha shape."""
    if len(points) < 4:
        return points

    points_2d = points[:, :2]
    tri = Delaunay(points_2d)
    edge_counts = {}

    for ia, ib, ic in tri.simplices:
        pa, pb, pc = points_2d[ia], points_2d[ib], points_2d[ic]

        a = np.linalg.norm(pa - pb)
        b = np.linalg.norm(pb - pc)
        c = np.linalg.norm(pc - pa)

        s = (a + b + c) / 2.0
        area = np.sqrt(max(s * (s - a) * (s - b) * (s - c), 0.0))
        circum_r = (a * b * c) / (4.0 * area) if area > 1e-12 else np.inf

        if circum_r < alpha:
            for edge in ((ia, ib), (ib, ic), (ic, ia)):
                sorted_edge = (edge[0], edge[1]) if edge[0] < edge[1] else (edge[1], edge[0])
                edge_counts[sorted_edge] = edge_counts.get(sorted_edge, 0) + 1

    boundary_indices = set()
    for edge, count in edge_counts.items():
        if count == 1:
            boundary_indices.add(edge[0])
            boundary_indices.add(edge[1])

    if not boundary_indices:
        return np.empty((0, 3), dtype=np.float64)

    return points[sorted(boundary_indices)]


def collapse_outer_bin(bin_entries: list[tuple[float, np.ndarray]], band_width: float = 0.5) -> np.ndarray:
    """
    Collapse a lateral bin to a single boundary point using only points near the
    outermost 90th-percentile lateral distance, rejecting interior alpha-shape holes.
    """
    lat_dists = np.array([entry[0] for entry in bin_entries], dtype=np.float64)
    pts = np.array([entry[1] for entry in bin_entries], dtype=np.float64)

    outer_ref = np.percentile(lat_dists, 90.0)
    mask = np.abs(lat_dists - outer_ref) <= band_width
    selected = pts[mask] if np.any(mask) else pts
    return np.mean(selected, axis=0)


def process_boundaries_via_trajectory(
    points: np.ndarray,
    trajectory: np.ndarray,
    min_lateral: float = 1.0,
    max_lateral: float = 12.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Bisects boundary points into left/right edges using trajectory tangent vectors
    and collapses each longitudinal step using the outer lateral band.
    """
    if len(points) == 0 or len(trajectory) < 2:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    traj_tree = cKDTree(trajectory)
    _, s_indices = traj_tree.query(points[:, :2])

    left_bins: dict[int, list[tuple[float, np.ndarray]]] = {}
    right_bins: dict[int, list[tuple[float, np.ndarray]]] = {}

    for i, pt in enumerate(points):
        idx = int(s_indices[i])
        t_current = trajectory[idx]

        ahead_idx = idx + 1
        while ahead_idx < len(trajectory) and np.linalg.norm(trajectory[ahead_idx] - t_current) < 0.5:
            ahead_idx += 1

        if ahead_idx < len(trajectory):
            heading_vec = trajectory[ahead_idx] - t_current
        else:
            back_idx = idx - 1
            while back_idx >= 0 and np.linalg.norm(t_current - trajectory[back_idx]) < 0.5:
                back_idx -= 1
            if back_idx >= 0:
                heading_vec = t_current - trajectory[back_idx]
            else:
                continue

        heading_norm = np.linalg.norm(heading_vec)
        if heading_norm < 1e-6:
            continue

        point_vec = pt[:2] - t_current
        cross_prod = heading_vec[0] * point_vec[1] - heading_vec[1] * point_vec[0]
        lateral_dist = cross_prod / heading_norm

        if min_lateral < lateral_dist < max_lateral:
            left_bins.setdefault(idx, []).append((lateral_dist, pt))
        elif -max_lateral < lateral_dist < -min_lateral:
            right_bins.setdefault(idx, []).append((abs(lateral_dist), pt))

    sorted_left = [collapse_outer_bin(left_bins[idx]) for idx in sorted(left_bins.keys())]
    sorted_right = [collapse_outer_bin(right_bins[idx]) for idx in sorted(right_bins.keys())]

    left_arr = np.array(sorted_left, dtype=np.float64) if sorted_left else np.empty((0, 3), dtype=np.float64)
    right_arr = np.array(sorted_right, dtype=np.float64) if sorted_right else np.empty((0, 3), dtype=np.float64)
    return left_arr, right_arr


def resample_trajectory(trajectory: np.ndarray, step: float = 1.0) -> tuple[np.ndarray, float]:
    """Resamples the trajectory at uniform arc-length intervals, preserving the final endpoint."""
    traj_array = np.asarray(trajectory, dtype=np.float64)
    if len(traj_array) < 2:
        return traj_array, 0.0

    diffs = np.diff(traj_array, axis=0)
    dists = np.linalg.norm(diffs, axis=1)
    cum_dists = np.insert(np.cumsum(dists), 0, 0.0)

    total_length = float(cum_dists[-1])
    print(f"      -> Total trajectory path length: {total_length:.2f} meters")

    if total_length <= 0.0:
        raise ValueError("Trajectory length is 0! The car never moved according to the metadata.")

    new_dists = np.arange(0.0, total_length, step)
    if len(new_dists) == 0 or (total_length - new_dists[-1]) > 1e-3:
        new_dists = np.append(new_dists, total_length)

    new_x = np.interp(new_dists, cum_dists, traj_array[:, 0])
    new_y = np.interp(new_dists, cum_dists, traj_array[:, 1])

    return np.column_stack((new_x, new_y)), total_length


def prettify_xml(elem) -> str:
    """Return a pretty-printed XML string."""
    rough_string = ET.tostring(elem, "utf-8")
    reparsed = minidom.parseString(rough_string)
    return reparsed.toprettyxml(indent="  ")


def main():
    input_file = ROAD_SURFACE_PCD
    output_file = LANELET2_MAP

    print("[1/7] Loading PCD data and JSON metadata...")
    if not input_file.is_file():
        raise FileNotFoundError(f"[!] Point cloud '{input_file}' missing. Run Phase 2 first.")

    pcd = o3d.io.read_point_cloud(str(input_file))
    points = np.asarray(pcd.points, dtype=np.float64)
    if len(points) == 0:
        raise ValueError(f"[!] Loaded empty point cloud from '{input_file}'.")

    origin_lat, origin_lon, projection_type, raw_trajectory = load_metadata()
    print(f"      -> Loaded {len(points):,} points.")
    print(f"      -> Loaded {len(raw_trajectory)} raw trajectory steps.")

    trajectory, total_length = resample_trajectory(raw_trajectory, step=1.0)
    print(f"      -> Resampled trajectory to {len(trajectory)} smooth 1m steps.")

    print("[2/7] Extracting outer boundary crust (Alpha Shape)...")
    boundary_crust = extract_alpha_shape_boundary(points, alpha=2.0)
    print(f"      -> Extracted {len(boundary_crust)} crust points.")

    print("[3/7] Bisecting and extracting outer lane boundaries...")
    sorted_left, sorted_right = process_boundaries_via_trajectory(
        boundary_crust, trajectory, min_lateral=1.0, max_lateral=12.0
    )
    print(f"      -> Filtered Left lane nodes:  {len(sorted_left)}")
    print(f"      -> Filtered Right lane nodes: {len(sorted_right)}")

    if len(sorted_left) < 2 or len(sorted_right) < 2:
        raise RuntimeError(
            "Failed to extract sufficient points for both left and right lane boundaries. "
            "Check alpha/min_lateral/max_lateral thresholds."
        )

    # Use a shared node count so left and right boundaries pair 1-to-1 around curves
    shared_num_nodes = max(int(round(total_length)), 10)
    print(f"[4/7] Applying B-Spline smoothing ({shared_num_nodes} nodes per side)...")
    sorted_left = smooth_boundary_spline(sorted_left, num_nodes=shared_num_nodes, smooth_per_point=0.25)
    sorted_right = smooth_boundary_spline(sorted_right, num_nodes=shared_num_nodes, smooth_per_point=0.25)

    print(f"      -> Smoothed Left lane nodes:  {len(sorted_left)}")
    print(f"      -> Smoothed Right lane nodes: {len(sorted_right)}")

    print("[5/7] Constructing Lanelet2 XML (WGS84 Inverse Projection)...")
    root = ET.Element("osm", version="0.6")
    node_id_counter = -1
    left_node_ids = []
    right_node_ids = []

    geo_converter = GeoConverter(origin_lat, origin_lon, alt_0=0.0, projection=projection_type)

    for pt in sorted_left:
        lat, lon, _ = geo_converter.enu_to_geo(pt[0], pt[1], 0.0)
        node = ET.SubElement(root, "node", id=str(node_id_counter), lat=str(lat), lon=str(lon))
        ET.SubElement(node, "tag", k="ele", v=str(pt[2]))
        left_node_ids.append(node_id_counter)
        node_id_counter -= 1

    for pt in sorted_right:
        lat, lon, _ = geo_converter.enu_to_geo(pt[0], pt[1], 0.0)
        node = ET.SubElement(root, "node", id=str(node_id_counter), lat=str(lat), lon=str(lon))
        ET.SubElement(node, "tag", k="ele", v=str(pt[2]))
        right_node_ids.append(node_id_counter)
        node_id_counter -= 1

    left_way_id = node_id_counter - 1
    left_way = ET.SubElement(root, "way", id=str(left_way_id))
    for nid in left_node_ids:
        ET.SubElement(left_way, "nd", ref=str(nid))
    ET.SubElement(left_way, "tag", k="type", v="line_thin")
    ET.SubElement(left_way, "tag", k="subtype", v="solid")

    right_way_id = left_way_id - 1
    right_way = ET.SubElement(root, "way", id=str(right_way_id))
    for nid in right_node_ids:
        ET.SubElement(right_way, "nd", ref=str(nid))
    ET.SubElement(right_way, "tag", k="type", v="line_thin")
    ET.SubElement(right_way, "tag", k="subtype", v="solid")

    relation_id = right_way_id - 1
    relation = ET.SubElement(root, "relation", id=str(relation_id))
    ET.SubElement(relation, "member", type="way", ref=str(left_way_id), role="left")
    ET.SubElement(relation, "member", type="way", ref=str(right_way_id), role="right")
    ET.SubElement(relation, "tag", k="type", v="lanelet")
    ET.SubElement(relation, "tag", k="subtype", v="road")

    print("[6/7] Exporting Lanelet2 map...")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    xml_str = prettify_xml(root)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(xml_str)
    print(f"      -> Saved map to '{output_file}'.")

    print("[7/7] Generating top-down map verification overlay...")
    fig = plt.figure(figsize=(15, 15), facecolor="black")
    ax = fig.gca()
    ax.set_facecolor("black")

    ax.scatter(points[:, 0], points[:, 1], c="gray", s=1, alpha=0.3, label="Road Surface PCD")
    ax.plot(trajectory[:, 0], trajectory[:, 1], c="yellow", linewidth=1, linestyle="--", label="Trajectory")

    if len(sorted_left) > 0:
        ax.plot(sorted_left[:, 0], sorted_left[:, 1], c="red", linewidth=2, label="Left Boundary")
    if len(sorted_right) > 0:
        ax.plot(sorted_right[:, 0], sorted_right[:, 1], c="cyan", linewidth=2, label="Right Boundary")
    if len(sorted_left) == len(sorted_right) and len(sorted_left) > 0:
        centerline = 0.5 * (sorted_left + sorted_right)
        ax.plot(centerline[:, 0], centerline[:, 1], c="lime", linewidth=1.5, label="Centerline")

    ax.axis("equal")
    ax.legend(loc="upper right", facecolor="white")
    ax.set_title("HD Map Overlay Verification", color="white")

    VERIFICATION_OVERLAY.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(VERIFICATION_OVERLAY), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"      -> Verification image saved to '{VERIFICATION_OVERLAY}'.")


if __name__ == "__main__":
    main()