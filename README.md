# CARLA ROS 2 Autonomous Navigation Stack

![Language](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Simulator](https://img.shields.io/badge/CARLA-0.9.16-orange.svg)
![Middleware](https://img.shields.io/badge/ROS%202-Native-22314E.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> An end-to-end CARLA and native ROS 2 autonomy pipeline that converts raw 32-channel LiDAR and GNSS `.mcap` bags into Lanelet2 HD vector maps and executes real-time Pure Pursuit path tracking.

<p align="center">
  <img src="data_and_visuals/map_verification_overlay.png" alt="HD Map Overlay Verification" width="720" />
</p>

## Overview

Autonomous driving stacks often depend on pre-authored High-Definition (HD) maps that do not exist for custom or newly recorded routes. This project solves that end-to-end by recording synchronized LiDAR and GNSS streams from CARLA 0.9.16, isolating the drivable road surface with chunked RANSAC, extracting smooth Lanelet2 `.osm` lane boundaries via 2D alpha shapes and B-splines, and driving the resulting centerline in closed loop with a 20 Hz Pure Pursuit controller. All ROS 2 topics and intermediate artifacts standardize on a single ENU coordinate convention (`+X` East, `+Y` North, `+Z` Up) managed through a shared geo-projection module.

### Key Features

- **Unified CARLA ↔ ROS 2 ENU Geo-Projection:** Auto-detects the active CARLA map's geo-reference and projection (spherical Mercator vs. WGS84 Transverse Mercator) in `geo_utils.py`, eliminating coordinate mirroring and frame-skip origin drift.
- **Native MCAP Ingestion & Chunked RANSAC:** Parses ROS 2 `.mcap` bags directly with `rosbag2_py`, linearly interpolates GNSS timestamps to LiDAR scans, computes look-ahead trajectory headings, and segments road planes per temporal chunk to handle slopes.
- **Automated Lanelet2 `.osm` Generation:** Extracts road edges via Delaunay alpha shapes, filters interior holes using an outer lateral percentile band, fits equal-node B-splines to left/right boundaries, and exports standard Lanelet2 XML plus a top-down verification overlay.
- **Closed-Loop Pure Pursuit Navigation:** Runs a 20 Hz ROS 2 control stack using body-frame odometry velocity, speed-adaptive lookahead (`3.5 m–8.0 m`), local forward waypoint tracking, smooth approach deceleration, and latched goal stopping.

## Architecture

```mermaid
flowchart LR
    A[CARLA 0.9.16<br/>LiDAR + GNSS] -->|01_data_collector.py<br/>--mode collect| B[ROS 2 MCAP Bag]
    B -->|02_pointcloud_processor.py| C[Road Surface PCD<br/>+ Trajectory JSON]
    C -->|03_lanelet2_generator.py| D[Lanelet2 .osm Map<br/>+ Overlay PNG]
    D -->|global_planner_path.py| E[/global_plan/]
    A -->|01_data_collector.py<br/>--mode navigate| F[state_estimator.py<br/>Pose2D + Speed]
    E --> G[pure_pursuit_controller.py<br/>20 Hz Control]
    F --> G
    G -->|/carla/hero/vehicle_control_cmd| A
```

Offline map generation is decoupled from real-time navigation via `--mode collect` and `--mode navigate` in `01_data_collector.py`, allowing data collection before any `.osm` map exists while keeping CARLA's synchronous stepping deterministic.

### Project Structure

```text
Carla-HD-Map-generation/
├── data_and_visuals/          # Recorded .mcap bags, PCDs, Lanelet2 .osm maps, geo-origin JSON, and overlays
├── map_generation_pipeline/   # CARLA bridge (01), point cloud processor (02), and Lanelet2 generator (03)
├── ros2_navigaation_stack/    # Real-time ROS 2 nodes: global planner, state estimator, and Pure Pursuit controller
├── ros-carla-msgs/            # Git submodule providing carla_msgs definitions
├── geo_utils.py               # Shared paths, CARLA <-> ROS 2 ENU transforms, and geo-projection utilities
├── requirements.txt           # Python dependencies for offline mapping and visualization
├── LICENSE                    # MIT License
└── README.md
```

## Getting Started

### Prerequisites

- **OS:** Ubuntu 24.04 LTS (tested target for CARLA + ROS 2 runtime)
- **Simulator:** CARLA 0.9.16 (with Python API installed in your environment)
- **Middleware:** ROS 2 with `nav_msgs`, `geometry_msgs`, `std_msgs`, `rosbag2_py`, and MCAP storage plugin (`ros-<distro>-rosbag2-storage-mcap`)
- **Python:** 3.10+ with `numpy`, `scipy`, `open3d`, `pyproj`, and `matplotlib`

### Installation & Build

```bash
# Clone the repository with the ros-carla-msgs submodule
git clone --recurse-submodules [https://github.com/waxier137/Carla-HD-Map-generation.git](https://github.com/waxier137/Carla-HD-Map-generation.git)
cd Carla-HD-Map-generation

# Install Python dependencies
pip install -r requirements.txt

# Build and source carla_msgs in your ROS 2 workspace
colcon build --packages-select carla_msgs
source install/setup.bash
```

### Usage

Start the **CARLA 0.9.16** server first, then run all commands from the repository root with ROS 2 sourced.

#### 1. Collect Sensor Data

```bash
# Terminal 1: Spawn ego vehicle with autopilot and stream native ROS 2 sensors
python3 map_generation_pipeline/01_data_collector.py --mode collect

# Terminal 2: Record LiDAR, GNSS, and odometry into an MCAP bag
ros2 bag record -s mcap -o data_and_visuals/carla_raw_data/phase1_raw_data \
  /carla/hero/lidar/point_cloud /carla/hero/gnss /carla/hero/odometry
```

#### 2. Generate the Lanelet2 HD Map

```bash
# Process MCAP bag into segmented road surface PCD and trajectory metadata
python3 map_generation_pipeline/02_pointcloud_processor.py \
  --bag data_and_visuals/carla_raw_data/phase1_raw_data_0.mcap \
  --skip-frames 100 --max-frames 200 --ransac-chunk-frames 40

# Extract lane boundaries, fit B-splines, and export Lanelet2 XML + overlay PNG
python3 map_generation_pipeline/03_lanelet2_generator.py
```

#### 3. Run Autonomous Navigation

```bash
# Terminal 1: CARLA synchronous bridge (spawns ego vehicle at centerline start)
python3 map_generation_pipeline/01_data_collector.py --mode navigate

# Terminal 2: Publish /vehicle_state_2d and /vehicle_speed
python3 ros2_navigaation_stack/state_estimator.py

# Terminal 3: Publish /global_plan centerline from phase3_lanelet2_map.osm
python3 ros2_navigaation_stack/global_planner_path.py

# Terminal 4: Start 20 Hz Pure Pursuit steering and speed controller
python3 ros2_navigaation_stack/pure_pursuit_controller.py
```

#### CLI Flags

**`01_data_collector.py`**

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--mode` | *(required)* | `collect` (autopilot bag recording) or `navigate` (HD map ROS 2 control) |
| `--host` | `localhost` | CARLA server hostname or IP |
| `--port` | `2000` | CARLA server RPC port |
| `--fps` | `20.0` | Fixed synchronous simulation frame rate |
| `--spawn-index` | `None` | Optional CARLA map spawn index (`collect` mode only) |
| `--manual` | `false` | Disable CARLA Traffic Manager autopilot in `collect` mode |
| `--settle-ticks` | `20` | Settling ticks after spawn before accepting control (`navigate` mode) |

**`02_pointcloud_processor.py`**

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--bag` | `data_and_visuals/carla_raw_data/phase1_raw_data_0.mcap` | Path to input `.mcap` bag file |
| `--skip-frames` | `100` | Initial LiDAR frames to skip during warm-up |
| `--max-frames` | `200` | Maximum number of LiDAR frames to extract |
| `--voxel-size` | `0.2` | Open3D voxel downsampling resolution (meters) |
| `--ransac-dist` | `0.05` | RANSAC planar inlier distance threshold (meters) |
| `--ransac-chunk-frames` | `40` | Frames per RANSAC chunk to preserve slopes (`0` for single global plane) |
| `--max-gnss-dt` | `0.5` | Maximum allowed LiDAR-to-GNSS timestamp gap (seconds) |

<details>
<summary>Sample Output</summary>

```text
[1/7] Loading PCD data and JSON metadata...
      -> Loaded 84,210 points.
      -> Loaded 200 raw trajectory steps.
      -> Total trajectory path length: 142.60 meters
      -> Resampled trajectory to 144 smooth 1m steps.
[2/7] Extracting outer boundary crust (Alpha Shape)...
[3/7] Bisecting and extracting outer lane boundaries...
[4/7] Applying B-Spline smoothing (143 nodes per side)...
[5/7] Constructing Lanelet2 XML (WGS84 Inverse Projection)...
[6/7] Exporting Lanelet2 map...
      -> Saved map to 'data_and_visuals/phase3_lanelet2_map.osm'.
[7/7] Generating top-down map verification overlay...
      -> Verification image saved to 'data_and_visuals/map_verification_overlay.png'.
```

</details>

## Verification & Results

Verify the pipeline in two stages before tuning controller gains:

```bash
# 1. Offline verification (no CARLA/ROS 2 needed once PCD + metadata exist)
python3 map_generation_pipeline/03_lanelet2_generator.py

# 2. Live CARLA alignment check (inspect red debug centerline & vehicle spawn)
python3 map_generation_pipeline/01_data_collector.py --mode navigate
```

| Verification Stage | Expected Outcome |
| :--- | :--- |
| Map Overlay (`map_verification_overlay.png`) | Red (left), cyan (right), and lime (centerline) curves track the road surface cleanly with matching node counts. |
| CARLA Viewport Alignment (`--mode navigate`) | Red debug dots sit ~0.5 m above the driven road surface with no mirroring or origin offset, and the ego vehicle spawns aligned with the path. |
| Closed-Loop Tracking | Ego vehicle accelerates smoothly to 5.0 m/s, tracks lane curves without oscillation, decelerates within 8.0 m of the goal, and holds a permanent stop within 1.5 m of the final waypoint. |

## Limitations & Roadmap

**Known Limitations**
- Models a single continuous road lanelet (`relation` with one `left` and one `right` way); multi-lane highways, intersections, and traffic light regulatory elements are not yet segmented.
- Assumes no dynamic obstacles or traffic vehicles during closed-loop Pure Pursuit execution (no obstacle avoidance or local collision checking).
- Requires matching CARLA map geo-origin (`data_and_visuals/map_geo_origin.json`) between data collection and navigation runs.

**Roadmap**
- [x] Synchronized CARLA ↔ ROS 2 ENU bridge with separate `collect` and `navigate` modes
- [x] Linear GNSS-to-LiDAR interpolation, look-ahead heading estimation, and chunked RANSAC segmentation
- [x] Equal-node B-spline Lanelet2 exporter and arc-length-paired centerline planner
- [x] Velocity-fed Pure Pursuit controller with local search window and latched goal stopping
- [ ] Rename `ros2_navigaation_stack/` to `ros2_navigation_stack/` and add a ROS 2 launch file for one-command startup
- [ ] Add automated unit tests for `geo_utils.py`, boundary extraction, and Pure Pursuit steering math

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.