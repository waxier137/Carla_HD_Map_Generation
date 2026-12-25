#!/usr/bin/env python3
"""Shared paths, coordinate-frame conversions, and geo-projection for CARLA <-> ROS 2 ENU."""

import json
import math
from pathlib import Path
from pyproj import Proj

# --- Centralized Project Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data_and_visuals"
RAW_DATA_DIR = DATA_DIR / "carla_raw_data"

DEFAULT_BAG_PATH = RAW_DATA_DIR / "phase1_raw_data_0.mcap"
ROAD_SURFACE_PCD = DATA_DIR / "phase2_road_surface.pcd"
PHASE2_METADATA = DATA_DIR / "phase2_metadata.json"
LANELET2_MAP = DATA_DIR / "phase3_lanelet2_map.osm"
MAP_GEO_ORIGIN = DATA_DIR / "map_geo_origin.json"
VERIFICATION_OVERLAY = DATA_DIR / "map_verification_overlay.png"

EARTH_RADIUS_EQUATORIAL = 6378137.0


def carla_to_ros_position(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Convert CARLA left-handed (East, South, Up) to ROS 2 ENU (East, North, Up)."""
    return float(x), float(-y), float(z)


def ros_to_carla_position(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Convert ROS 2 ENU (East, North, Up) to CARLA left-handed (East, South, Up)."""
    return float(x), float(-y), float(z)


def carla_to_ros_euler_rad(
    roll_deg: float, pitch_deg: float, yaw_deg: float
) -> tuple[float, float, float]:
    """Convert CARLA Euler angles (deg, left-handed) to ROS 2 Euler angles (rad, right-handed)."""
    return (
        math.radians(roll_deg),
        math.radians(-pitch_deg),  # CARLA +pitch is nose-up; ROS 2 +pitch is nose-down
        math.radians(-yaw_deg),    # CARLA +yaw is CW; ROS 2 +yaw is CCW
    )


class GeoConverter:
    """Bidirectional converter between WGS84 (lat, lon, alt) and ROS 2 ENU (East, North, Up)."""

    def __init__(
        self,
        lat_0: float = 0.0,
        lon_0: float = 0.0,
        alt_0: float = 0.0,
        projection: str = "carla_mercator",
    ):
        self.lat_0 = float(lat_0)
        self.lon_0 = float(lon_0)
        self.alt_0 = float(alt_0)
        self.projection = projection

        if self.projection == "tmerc_wgs84":
            self._proj = Proj(
                proj="tmerc", lat_0=self.lat_0, lon_0=self.lon_0, ellps="WGS84"
            )
        elif self.projection == "carla_mercator":
            self._scale = math.cos(math.radians(self.lat_0))
            self._mx_0 = self._scale * math.radians(self.lon_0) * EARTH_RADIUS_EQUATORIAL
            self._my_0 = (
                self._scale
                * EARTH_RADIUS_EQUATORIAL
                * math.log(math.tan((90.0 + self.lat_0) * math.pi / 360.0))
            )
        else:
            raise ValueError(f"Unsupported projection type: {self.projection}")

    def geo_to_enu(self, lat: float, lon: float, alt: float = 0.0) -> tuple[float, float, float]:
        """Project WGS84 (lat, lon, alt) to local ROS 2 ENU (x=East, y=North, z=Up)."""
        if self.projection == "tmerc_wgs84":
            x, y = self._proj(lon, lat)
        else:
            mx = self._scale * math.radians(lon) * EARTH_RADIUS_EQUATORIAL
            my = (
                self._scale
                * EARTH_RADIUS_EQUATORIAL
                * math.log(math.tan((90.0 + lat) * math.pi / 360.0))
            )
            x = mx - self._mx_0
            y = my - self._my_0
        z = alt - self.alt_0
        return float(x), float(y), float(z)

    def enu_to_geo(self, x: float, y: float, z: float = 0.0) -> tuple[float, float, float]:
        """Inverse-project local ROS 2 ENU (x=East, y=North, z=Up) to WGS84 (lat, lon, alt)."""
        if self.projection == "tmerc_wgs84":
            lon, lat = self._proj(x, y, inverse=True)
        else:
            mx = self._mx_0 + x
            my = self._my_0 + y
            denom = self._scale * EARTH_RADIUS_EQUATORIAL
            lon = math.degrees(mx / denom)
            lat = math.degrees(2.0 * math.atan(math.exp(my / denom)) - math.pi / 2.0)
        alt = self.alt_0 + z
        return float(lat), float(lon), float(alt)


def save_map_geo_origin(carla_map, path: Path = MAP_GEO_ORIGIN) -> dict:
    """
    Query the active CARLA map for its (0, 0, 0) geolocation and auto-detect
    whether CARLA uses spherical Mercator or WGS84 Transverse Mercator.
    """
    import carla

    origin = carla_map.transform_to_geolocation(carla.Location(0.0, 0.0, 0.0))
    probe = carla_map.transform_to_geolocation(carla.Location(100.0, -100.0, 0.0))

    best_proj = "carla_mercator"
    best_err = float("inf")
    for candidate in ("carla_mercator", "tmerc_wgs84"):
        conv = GeoConverter(
            origin.latitude, origin.longitude, origin.altitude, projection=candidate
        )
        px, py, _ = conv.geo_to_enu(probe.latitude, probe.longitude, probe.altitude)
        err = math.hypot(px - 100.0, py - 100.0)
        if err < best_err:
            best_err = err
            best_proj = candidate

    data = {
        "lat_0": float(origin.latitude),
        "lon_0": float(origin.longitude),
        "alt_0": float(origin.altitude),
        "projection": best_proj,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
    return data


def load_map_geo_origin(path: Path = MAP_GEO_ORIGIN) -> GeoConverter:
    """Load the saved CARLA map geo-origin, falling back to (0, 0, 0) carla_mercator."""
    if path.is_file():
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return GeoConverter(
            lat_0=data.get("lat_0", 0.0),
            lon_0=data.get("lon_0", 0.0),
            alt_0=data.get("alt_0", 0.0),
            projection=data.get("projection", "carla_mercator"),
        )
    return GeoConverter(0.0, 0.0, 0.0, projection="carla_mercator")