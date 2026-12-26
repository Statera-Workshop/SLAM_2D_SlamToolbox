"""ros_base.py - Phase 5 baselines that need ROS 2 Humble (non-learning, CPU), first-pass check (S-run).

    python p5/ros_base.py --model slam_toolbox     # slam_toolbox cartographer amcl smac_lattice moveit2 behaviortree
The original ROS 2 packages run unchanged as separate processes; this script only simulates the inputs, starts the
nodes and scores the outputs. ROS is taken from P5_ROS_SETUP (default /opt/ros/humble/setup.bash).

slam_toolbox, cartographer   one simulated tour through a 21 x 14 m building with 6 rooms (360-beam laser, 10 Hz, wheel
              odometry with drift). Metric: RMSE of the online position estimate. Reference: odometry alone.
amcl          the same tour with the true map given and a wrong start pose (0.5 m, 0.3 rad).
              Metric: position RMSE. Reference: odometry from the same wrong start pose.
smac_lattice  60 start / goal poses in 1 building, robot radius 0.3 m, 0.5 m minimum turning radius. Metric: valid paths
              (re-checked against the exact geometry). Reference: the straight line is free.
moveit2       60 joint-space problems, own 6-joint arm among 10 spheres, OMPL RRT-Connect through move_group. Metric: valid
              plans (re-checked with own forward kinematics). Reference: the straight joint-space line is free.
behaviortree  500 random trees, BehaviorTree.CPP v3 against an independent interpreter of its documented rules.
              Metric: trees with identical ticks. Reference: always answering the most frequent result.
"""
import json
import os
import signal
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np

import ros_sim as sim
from navkit import run_model
from p3common import SEED

HERE = Path(__file__).resolve().parent
SETUP = os.environ.get("P5_ROS_SETUP", "/opt/ros/humble/setup.bash")
NOTES = {
    "slam_toolbox": "SLAM Toolbox (Macenski & Jambrecic 2021), ROS 2 Humble package, synchronous mapping node",
    "cartographer": "Cartographer 2D (Hess et al. 2016), ROS 2 Humble package cartographer_ros, laser + odometry, no IMU, "
                    "settings of the shipped revo_lds.lua (the default threshold closed false loops here)",
    "amcl": "AMCL (adaptive Monte Carlo localisation; Fox 2003, Thrun et al. 2005), ROS 2 Humble package nav2_amcl",
    "smac_lattice": "Smac State Lattice planner (Macenski et al. 2024), ROS 2 Humble package nav2_smac_planner, 5 cm / "
                    "0.5 m Ackermann primitives of the package",
    "moveit2": "MoveIt 2 (Coleman et al. 2014), ROS 2 Humble packages, move_group with the OMPL pipeline",
    "behaviortree": "BehaviorTree.CPP v3 (Faconti), ROS 2 Humble package behaviortree_cpp_v3",
}


class Ros:
    """Starts processes in a clean ROS environment (no conda paths), own DDS domain, this machine only."""

    def __init__(self, folder):
        if not Path(SETUP).exists():
            raise FileNotFoundError(f"ROS setup file {SETUP}")
        self.d, self.ps = folder, []
        import fcntl
        import tempfile
        for dom in range(20, 100):                                               # own domain: two jobs must never share one
            self.lock = open(Path(tempfile.gettempdir()) / f"p5_ros_domain_{dom}.lock", "w")
            try:
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                self.lock.close()
        self.log = open(folder / "nodes.log", "w")
        self.env = {k: os.environ[k] for k in ("HOME", "USER", "LANG") if k in os.environ}
        self.env |= {"PATH": os.environ.get("P5_ROS_PATH", "/usr/local/bin:/usr/bin:/bin"), "ROS_LOCALHOST_ONLY": "1",
                     "ROS_DOMAIN_ID": str(dom), "ROS_LOG_DIR": str(folder / "roslog"),
                     "OMP_NUM_THREADS": "1"}

    def need(self, *pkgs):
        r = self.run("; ".join(f"ros2 pkg prefix {p} >/dev/null 2>&1 || echo MISSING {p}" for p in pkgs), 60)
        if "MISSING" in r:
            raise ImportError(r.strip().replace("\n", ", "))

    def run(self, cmd, timeout, **kw):
        r = subprocess.run(["bash", "-c", f"source '{SETUP}'; {cmd}"], env=self.env, cwd=self.d, timeout=timeout,
                           stdout=subprocess.PIPE, stderr=self.log, text=True, **kw)
        return r.stdout

    def start(self, cmd):
        self.ps.append(subprocess.Popen(["bash", "-c", f"source '{SETUP}'; exec {cmd}"], env=self.env, cwd=self.d,
                                        stdout=self.log, stderr=self.log, start_new_session=True))

    def worker(self, args, timeout):
        out = self.run(f"python3 '{HERE / 'ros_worker.py'}' {args} 2>&1", timeout)
        self.log.write(out)
        dead = [p.args[2].split("exec ")[1][:60] for p in self.ps if p.poll() is not None]
        if "WORKER_OK" not in out or dead:
            raise RuntimeError(f"ROS run failed; ended nodes: {dead}; worker: {out[-600:]}")

    def __enter__(self):
        return self

    def __exit__(self, *a):
        for s in (signal.SIGINT, signal.SIGKILL):
            for p in self.ps:
                if p.poll() is None:
                    try:
                        os.killpg(p.pid, s)
                    except ProcessLookupError:
                        pass
            end = time.time() + 8
            while time.time() < end and any(p.poll() is None for p in self.ps):
                time.sleep(0.2)
        self.log.close()
        self.lock.close()


def params(folder, node, d):
    """ROS parameter file; JSON is valid YAML."""
    f = folder / f"{node.strip('/').replace('/', '_').replace('*', 'all')}.yaml"
    f.write_text(json.dumps({node: {"ros__parameters": d}}, indent=1))
    return f


# ================================================================== 2D SLAM and localisation
RATE = 2.0
LUA = """include "map_builder.lua"
include "trajectory_builder.lua"
options = {
  map_builder = MAP_BUILDER, trajectory_builder = TRAJECTORY_BUILDER,
  map_frame = "map", tracking_frame = "base_link", published_frame = "odom", odom_frame = "odom",
  provide_odom_frame = false, publish_frame_projected_to_2d = true, use_pose_extrapolator = true,
  use_odometry = true, use_nav_sat = false, use_landmarks = false,
  num_laser_scans = 1, num_multi_echo_laser_scans = 0, num_subdivisions_per_laser_scan = 1, num_point_clouds = 0,
  lookup_transform_timeout_sec = 0.2, submap_publish_period_sec = 0.3, pose_publish_period_sec = 5e-3,
  trajectory_publish_period_sec = 30e-3, rangefinder_sampling_ratio = 1., odometry_sampling_ratio = 1.,
  fixed_frame_pose_sampling_ratio = 1., imu_sampling_ratio = 1., landmarks_sampling_ratio = 1.,
}
MAP_BUILDER.use_trajectory_builder_2d = true
-- values of revo_lds.lua (2D laser robot) shipped with cartographer_ros, unchanged
TRAJECTORY_BUILDER_2D.submaps.num_range_data = 35
TRAJECTORY_BUILDER_2D.min_range = 0.3
TRAJECTORY_BUILDER_2D.max_range = 8.
TRAJECTORY_BUILDER_2D.missing_data_ray_length = 1.
TRAJECTORY_BUILDER_2D.use_imu_data = false
TRAJECTORY_BUILDER_2D.use_online_correlative_scan_matching = true
TRAJECTORY_BUILDER_2D.real_time_correlative_scan_matcher.linear_search_window = 0.1
TRAJECTORY_BUILDER_2D.real_time_correlative_scan_matcher.translation_delta_cost_weight = 10.
TRAJECTORY_BUILDER_2D.real_time_correlative_scan_matcher.rotation_delta_cost_weight = 1e-1
POSE_GRAPH.optimization_problem.huber_scale = 1e2
POSE_GRAPH.optimize_every_n_nodes = 35
POSE_GRAPH.constraint_builder.min_score = 0.65
return options
"""


def tour(rng, run, kind):
    d = run.dir.resolve()
    z = sim.make_run(rng)
    np.savez(d / "run.npz", odom=z["odom"], scans=z["scans"], idx=z["idx"], dt=z["dt"])
    truth, odom = z["truth"][z["idx"]], z["odom"][z["idx"]]
    names, t = "", len(z["odom"]) * z["dt"]
    with Ros(d) as ros:
        if kind == "slam_toolbox":
            ros.need("slam_toolbox")
            f = params(d, "slam_toolbox", dict(
                use_sim_time=True, mode="mapping", odom_frame="odom", map_frame="map", base_frame="base_link",
                scan_topic="/scan", solver_plugin="solver_plugins::CeresSolver", resolution=0.05, max_laser_range=12.0,
                minimum_time_interval=0.0, minimum_travel_distance=0.2, minimum_travel_heading=0.2,
                transform_publish_period=0.02, map_update_interval=5.0, transform_timeout=0.5, tf_buffer_duration=30.0,
                stack_size_to_use=40000000, use_scan_matching=True, do_loop_closing=True))
            ros.start(f"ros2 run slam_toolbox sync_slam_toolbox_node --ros-args --params-file '{f}'")
            start = np.zeros(3)
        elif kind == "cartographer":
            ros.need("cartographer_ros")
            (d / "p5.lua").write_text(LUA)
            ros.start(f"ros2 run cartographer_ros cartographer_node -configuration_directory '{d}' "
                      "-configuration_basename p5.lua --ros-args -p use_sim_time:=true")
            start = np.zeros(3)
        else:
            ros.need("nav2_amcl", "nav2_map_server")
            sim.write_map(z["boxes"], d)
            a = rng.uniform(-np.pi, np.pi)
            start = truth[0] + [0.5 * np.cos(a), 0.5 * np.sin(a), 0.3 * rng.choice([-1, 1])]
            f = params(d, "map_server", dict(use_sim_time=True, yaml_filename=str(d / "map.yaml")))
            ros.start(f"ros2 run nav2_map_server map_server --ros-args --params-file '{f}'")
            f = params(d, "amcl", dict(
                use_sim_time=True, base_frame_id="base_link", odom_frame_id="odom", global_frame_id="map",
                scan_topic="scan", robot_model_type="nav2_amcl::DifferentialMotionModel", laser_model_type="likelihood_field",
                max_particles=3000, min_particles=500, laser_max_range=12.0, max_beams=60, update_min_d=0.1,
                update_min_a=0.1, tf_broadcast=True, set_initial_pose=True,
                initial_pose=dict(x=float(start[0]), y=float(start[1]), z=0.0, yaw=float(start[2]))))
            ros.start(f"ros2 run nav2_amcl amcl --ros-args --params-file '{f}'")
            names = "map_server amcl"
        ros.worker(f"replay '{d}' {RATE} {names}", 240 + t / RATE * 2)
    mo = np.load(d / "map_odom.npy")
    ok = np.isfinite(mo[:, 0])
    if kind == "amcl":
        gt, ref = truth, sim.compose(start, odom)
    else:                                                                         # map frame = first pose of the tour
        gt, ref = sim.compose(sim.inverse(truth[0]), truth), odom
    est = np.where(ok[:, None], sim.compose(np.nan_to_num(mo), odom), ref)        # before the first output: reference
    e, r = np.linalg.norm(est[:, :2] - gt[:, :2], axis=1), np.linalg.norm(ref[:, :2] - gt[:, :2], axis=1)
    for k in range(0, len(e), 20):
        run.log(k, error_m=float(e[k]), reference_m=float(r[k]))
    v, rv = float(np.sqrt(np.mean(e ** 2))), float(np.sqrt(np.mean(r ** 2)))
    good = v < rv and ok.mean() > 0.9
    return dict(ok=good, value=v, ref=rv, metric="online position RMSE m (lower is better)",
                reason="below odometry alone" if good else "not below odometry alone, or no output for 10 % of the run",
                notes=f"{t:.0f} s run, {np.linalg.norm(np.diff(z['truth'][:, :2], axis=0), axis=1).sum():.0f} m driven, "
                      f"{len(e)} scans, output for {ok.mean():.2f} of the scans, largest error {e.max():.2f} m, final error "
                      f"{e[-1]:.2f} m (odometry {r[-1]:.2f} m), replay at {RATE:.0f}x real time")


# ================================================================== Smac lattice
def m_smac(rng, run):
    d, N, R = run.dir.resolve(), 60, 0.3
    while True:
        boxes, rooms = sim.building(rng)
        g = sim.grid(boxes, R + 0.15, 0.1)
        if all(sim.route(g, rooms[0], r, 0.1) for r in rooms[1:] if not g[int(r[1] / 0.1), int(r[0] / 0.1)]):
            break
    sim.write_map(boxes, d)

    def free(P, margin=0.0):
        P = np.asarray(P, float)[:, None, :2]
        dx = np.maximum(np.maximum(boxes[None, :, 0] - P[..., 0], P[..., 0] - boxes[None, :, 2]), 0)
        dy = np.maximum(np.maximum(boxes[None, :, 1] - P[..., 1], P[..., 1] - boxes[None, :, 3]), 0)
        return bool((np.hypot(dx, dy) >= R + margin).all())
    prob = []
    while len(prob) < N:
        s, t = ([*rng.uniform([1, 1], [sim.W - 1, sim.H - 1]), rng.uniform(-np.pi, np.pi)] for _ in range(2))
        if np.hypot(s[0] - t[0], s[1] - t[1]) > 4 and free([s, t], 0.3) and sim.route(g, s, t, 0.1):
            prob.append((s, t))
    (d / "problems.json").write_text(json.dumps(prob))
    with Ros(d) as ros:
        ros.need("nav2_smac_planner", "nav2_planner", "nav2_map_server", "tf2_ros")
        share = Path(ros.run("ros2 pkg prefix --share nav2_smac_planner", 30).strip())
        lat = share / "sample_primitives/5cm_resolution/0.5m_turning_radius/ackermann/output.json"
        if not lat.exists():
            raise FileNotFoundError("lattice primitives of nav2_smac_planner")
        f = params(d, "map_server", dict(yaml_filename=str(d / "map.yaml")))
        ros.start(f"ros2 run nav2_map_server map_server --ros-args --params-file '{f}'")
        ros.start("ros2 run tf2_ros static_transform_publisher --x 3.5 --y 3.5 --frame-id map --child-frame-id base_link")
        f = params(d, "planner_server", dict(planner_plugins=["GridBased"], GridBased=dict(
            plugin="nav2_smac_planner/SmacPlannerLattice", lattice_filepath=str(lat), allow_unknown=False,
            tolerance=0.25, max_iterations=1000000, max_planning_time=5.0, analytic_expansion_ratio=3.5,
            reverse_penalty=2.0, change_penalty=0.05, non_straight_penalty=1.05, cost_penalty=2.0, rotation_penalty=5.0,
            retrospective_penalty=0.015, lookup_table_size=20.0, cache_obstacle_heuristic=False,
            allow_reverse_expansion=False, smooth_path=False)))
        g_ = params(d, "global_costmap/global_costmap", dict(
            global_frame="map", robot_base_frame="base_link", robot_radius=R + 0.08,          # + one cell diagonal
             resolution=0.05,
            track_unknown_space=True, plugins=["static_layer", "inflation_layer"],
            static_layer=dict(plugin="nav2_costmap_2d::StaticLayer", map_subscribe_transient_local=True),
            inflation_layer=dict(plugin="nav2_costmap_2d::InflationLayer", inflation_radius=0.7, cost_scaling_factor=5.0)))
        g_.write_text(json.dumps({"global_costmap": {"global_costmap": json.loads(g_.read_text())[
            "global_costmap/global_costmap"]}}, indent=1))
        ros.start(f"ros2 run nav2_planner planner_server --ros-args --params-file '{f}' --params-file '{g_}'")
        ros.worker(f"plan '{d}' map_server planner_server", 1500)
    out = json.loads((d / "plans.json").read_text())
    won = ref = bad = 0
    L, curv = [], []
    for i, ((s, t), o) in enumerate(zip(prob, out)):
        ref += free(np.linspace(s[:2], t[:2], 400))
        p = np.array(o["path"])
        if len(p) > 1:
            st = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1)
            dense = np.concatenate([np.linspace(a, b, 5) for a, b in zip(p[:, :2], p[1:, :2])])
            ok = free(dense) and st.max() < 0.6 and np.linalg.norm(p[0, :2] - s[:2]) < 0.1 \
                and np.linalg.norm(p[-1, :2] - t[:2]) < 0.3 and abs(np.sin((p[-1, 2] - t[2]) / 2)) < 0.15
            won, bad = won + ok, bad + (not ok)
            L.append(st.sum() / np.linalg.norm(np.subtract(s[:2], t[:2])))
        run.log(i, success=won / (i + 1), seconds=o["sec"])
    v, r = won / N, ref / N
    good = v > r and bad <= 0.05 * N
    return dict(ok=good, value=v, ref=r, metric="valid path rate",
                reason="above the free straight line, at most 5 % invalid paths" if good else
                "not above the free straight line, or more than 5 % invalid paths",
                notes=f"{N} problems, {bad} paths rejected by the re-check, {N - won - bad} without a path, median planning "
                      f"time {np.median([o['sec'] for o in out]):.3f} s, path / straight distance {np.mean(L) if L else 0:.2f}")


# ================================================================== MoveIt 2
AX = ["z", "y", "y", "z", "y", "z"]
LEN = [0.25, 0.4, 0.35, 0.12, 0.12, 0.1]
RAD, BASE = 0.045, 0.2
LOW, UP = np.array([-3.0, -1.6, -2.4, -3.0, -1.8, -3.0]), np.array([3.0, 1.6, 2.4, 3.0, 1.8, 3.0])


def robot():
    cyl = lambda L: (f'<origin xyz="0 0 {L / 2}"/><geometry><cylinder radius="{RAD}" length="{L}"/></geometry>')
    u = ['<robot name="p5arm"><link name="world"/>',
         '<joint name="fix" type="fixed"><parent link="world"/><child link="l0"/></joint>',
         f'<link name="l0"><visual>{cyl(BASE)}</visual><collision>{cyl(BASE)}</collision></link>']
    for i, (a, L) in enumerate(zip(AX, LEN)):
        u.append(f'<link name="l{i + 1}"><visual>{cyl(L)}</visual><collision>{cyl(L)}</collision></link>'
                 f'<joint name="j{i + 1}" type="revolute"><parent link="l{i}"/><child link="l{i + 1}"/>'
                 f'<origin xyz="0 0 {([BASE] + LEN)[i]}"/><axis xyz="{"0 0 1" if a == "z" else "0 1 0"}"/>'
                 f'<limit lower="{LOW[i]}" upper="{UP[i]}" effort="50" velocity="2"/></joint>')
    off = "".join(f'<disable_collisions link1="l{i}" link2="l{j}" reason="near"/>' for i in range(7)
                  for j in range(i + 1, min(i + 4, 7)))
    return "".join(u) + "</robot>", ('<robot name="p5arm"><group name="arm"><chain base_link="world" tip_link="l6"/>'
                                     f'</group>{off}</robot>')


def arm_points(q):
    T, P = np.eye(4), []
    T[2, 3] = BASE
    for a, L, x in zip(AX, LEN, q):
        c, s = np.cos(x), np.sin(x)
        R = np.eye(4)
        R[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]] if a == "z" else [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        T = T @ R
        z = np.linspace(0, L - (RAD if L == LEN[-1] else 0), 6)
        P.append(T[:3, 3] + z[:, None] * T[:3, 2])
        T[:3, 3] = T[:3, 3] + L * T[:3, 2]
    return np.concatenate(P)


def arm_free(q, S, margin):
    P = arm_points(q)
    return bool((np.linalg.norm(P[:, None] - S[None, :, :3], axis=2) - S[None, :, 3] - RAD > margin).all())


def m_moveit(rng, run):
    d, N = run.dir.resolve(), 60
    prob = []
    while len(prob) < N:
        S = []
        while len(S) < 10:
            c = np.array([*rng.uniform(-0.9, 0.9, 2), rng.uniform(0.2, 1.3)])
            if np.hypot(c[0], c[1]) > 0.3:
                S.append([*c, rng.uniform(0.08, 0.18)])
        S = np.array(S)
        a, b = rng.uniform(LOW, UP) * 0.8, rng.uniform(LOW, UP) * 0.8
        if arm_free(a, S, 0.03) and arm_free(b, S, 0.03) and min(arm_points(a)[12:, 2].min(), arm_points(b)[12:, 2].min()) > 0.15:
            prob.append(dict(spheres=S.tolist(), start=a.tolist(), goal=b.tolist()))
    (d / "problems.json").write_text(json.dumps(prob))
    urdf, srdf = robot()
    lim = {f"j{i + 1}": dict(has_velocity_limits=True, max_velocity=2.0, has_acceleration_limits=True, max_acceleration=2.0)
           for i in range(6)}
    f = params(d, "/**", dict(
        robot_description=urdf, robot_description_semantic=srdf, robot_description_planning=dict(joint_limits=lim),
        planning_pipelines=["ompl"], default_planning_pipeline="ompl", allow_trajectory_execution=False,
        publish_robot_description_semantic=True, monitor_dynamics=False, capabilities="", disable_capabilities="",
        ompl=dict(planning_plugin="ompl_interface/OMPLPlanner", start_state_max_bounds_error=0.1,
                  request_adapters="default_planner_request_adapters/FixWorkspaceBounds "
                                   "default_planner_request_adapters/FixStartStateBounds",
                  planner_configs=dict(RRTConnect=dict(type="geometric::RRTConnect", range=0.0)),
                  arm=dict(default_planner_config="RRTConnect", planner_configs=["RRTConnect"],
                           projection_evaluator="joints(j1,j2)", longest_valid_segment_fraction=0.002))))
    with Ros(d) as ros:
        ros.need("moveit_ros_move_group", "moveit_planners_ompl")
        ros.start(f"ros2 run moveit_ros_move_group move_group --ros-args --params-file '{f}'")
        ros.worker(f"moveit '{d}'", 2400)
    out = json.loads((d / "plans.json").read_text())
    won = ref = bad = 0
    for i, (p, o) in enumerate(zip(prob, out)):
        S = np.array(p["spheres"])
        ref += all(arm_free(q, S, 0) for q in np.linspace(p["start"], p["goal"], 200))
        w = np.array(o["way"])
        if len(w) > 1:
            dense = np.concatenate([np.linspace(a, b, 40) for a, b in zip(w, w[1:])])
            ok = all(arm_free(q, S, -0.01) for q in dense) and np.abs(w[0] - p["start"]).max() < 1e-2 \
                and np.abs(w[-1] - p["goal"]).max() < 1e-2
            won, bad = won + ok, bad + (not ok)
        run.log(i, success=won / (i + 1), seconds=o["sec"])
    v, r = won / N, ref / N
    good = v > r and bad == 0
    return dict(ok=good, value=v, ref=r, metric="valid plan rate",
                reason="above the straight joint-space line, all plans valid" if good else
                "not above the straight joint-space line, or invalid plans",
                notes=f"{N} problems, {bad} plans rejected by the re-check, error codes of the rest "
                      f"{dict(Counter(o['code'] for o in out if not o['way']))}, median time "
                      f"{np.median([o['sec'] for o in out]):.3f} s")


# ================================================================== BehaviorTree.CPP
SEQ, FAL, RSEQ, RFAL = "Sequence", "Fallback", "ReactiveSequence", "ReactiveFallback"


class Ref:
    """Own interpreter of the documented v3 rules (memory on RUNNING, reactive restart, halt resets the memory)."""

    def __init__(self, t, scripts):
        self.t, self.s, self.n, self.m = t, scripts, [0] * len(scripts), {}

    def halt(self, t):
        self.m.pop(id(t), None)
        for c in t[1] if t[0] != "Leaf" else []:
            self.halt(c)

    def tick(self, t):
        k = t[0]
        if k == "Leaf":
            i = t[1]
            c = self.s[i][min(self.n[i], len(self.s[i]) - 1)]
            self.n[i] += 1
            return c
        if k in ("Inverter", "ForceSuccess", "ForceFailure"):
            r = self.tick(t[1][0])
            if r == "R":
                return r
            return {"Inverter": "F" if r == "S" else "S", "ForceSuccess": "S", "ForceFailure": "F"}[k]
        go = "S" if k in (SEQ, RSEQ) else "F"
        mem = k in (SEQ, FAL)
        i = self.m.get(id(t), 0) if mem else 0
        while i < len(t[1]):
            r = self.tick(t[1][i])
            if r == "R":
                if mem:
                    self.m[id(t)] = i
                else:
                    for j, c in enumerate(t[1]):
                        if j != i:
                            self.halt(c)
                return "R"
            if r != go:
                self.halt(t)
                return r
            i += 1
        self.halt(t)
        return go


def m_bt(rng, run):
    d, N = run.dir.resolve(), 500
    trees = []

    def make(depth, scripts, top=False):
        if not top and (depth == 0 or rng.random() < 0.35):
            scripts.append("".join(rng.choice(list("RSF"), p=[0.4, 0.35, 0.25], size=rng.integers(1, 5)))
                           + str(rng.choice(["S", "F"])))
            return ("Leaf", len(scripts) - 1)
        if not top and rng.random() < 0.25:
            return (str(rng.choice(["Inverter", "ForceSuccess", "ForceFailure"])), [make(depth - 1, scripts)])
        return (str(rng.choice([SEQ, FAL, RSEQ, RFAL])), [make(depth - 1, scripts) for _ in range(rng.integers(2, 5))])

    def xml(t):
        return f'<Leaf id="{t[1]}"/>' if t[0] == "Leaf" else f"<{t[0]}>{''.join(map(xml, t[1]))}</{t[0]}>"
    while len(trees) < N:
        s = []
        trees.append((make(3, s, True), s))
    text = f"{N}\n" + "".join(f'<root main_tree_to_execute="M"><BehaviorTree ID="M">{xml(t)}</BehaviorTree></root>\n'
                              f"{len(s)} {' '.join(s)}\n" for t, s in trees)
    with Ros(d) as ros:
        ros.need("behaviortree_cpp_v3")
        pre = ros.run("ros2 pkg prefix behaviortree_cpp_v3", 30).strip()
        out = ros.run(f"${{CXX:-g++}} -std=c++17 -O1 '{HERE / 'bt_check.cpp'}' -o '{d / 'bt_check'}' "
                      f"-I{pre}/include -I{pre}/include/behaviortree_cpp_v3 -L{pre}/lib "
                      f"-Wl,-rpath,{pre}/lib -lbehaviortree_cpp_v3 && echo BUILD_OK", 300)
        if "BUILD_OK" not in out:
            raise ImportError("bt_check.cpp did not compile (see nodes.log)")
        got = ros.run(f"'{d / 'bt_check'}'", 120, input=text).strip().splitlines()
    want = []
    for t, s in trees:
        r, o = Ref(t, s), ""
        for _ in range(30):
            o += r.tick(t)
            if o[-1] != "R":
                break
        want.append(" ".join([o, *map(str, r.n)]))
    same = [a == b for a, b in zip(got, want)] if len(got) == N else [False]
    for k in range(0, N, 25):
        run.log(k, identical=float(np.mean(same[:k + 25])))
    v = float(np.mean(same))
    end = Counter(w.split()[0] for w in want)
    r = end.most_common(1)[0][1] / N
    diff = [f"{xml(trees[i][0])} {trees[i][1]} got {got[i]} want {want[i]}" for i, x in enumerate(same) if not x][:3]
    (d / "differences.txt").write_text("\n".join(diff))
    return dict(ok=v == 1.0, value=v, ref=r, metric="trees with identical ticks",
                reason="every tree runs as documented" if v == 1 else "some trees differ from the documented rules",
                notes=f"{N} trees, {sum(len(s) for _, s in trees)} leaves, {sum(len(w.split()[0]) for w in want)} ticks, "
                      f"{sum(not x for x in same)} trees differ; tick results and ticks per leaf compared")


if __name__ == "__main__":
    run_model({"slam_toolbox": lambda g, r: tour(g, r, "slam_toolbox"), "cartographer": lambda g, r: tour(g, r, "cartographer"),
               "amcl": lambda g, r: tour(g, r, "amcl"), "smac_lattice": m_smac, "moveit2": m_moveit, "behaviortree": m_bt},
              NOTES, "rosb", "NAV_N")
