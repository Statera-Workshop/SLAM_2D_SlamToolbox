"""ros_worker.py - rclpy side of the ROS 2 baselines; started by ros_base.py with the Python of the ROS installation.

    ros_worker.py replay <dir> <rate> [lifecycle nodes ...]    laser + odometry replay, records map -> odom
    ros_worker.py plan   <dir> [lifecycle nodes ...]           compute_path_to_pose for every problem
    ros_worker.py moveit <dir>                                 plan_kinematic_path for every problem
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter


def yaw_q(y):
    from geometry_msgs.msg import Quaternion
    return Quaternion(z=float(np.sin(y / 2)), w=float(np.cos(y / 2)))


def call(node, cli, req, timeout):
    f = cli.call_async(req)
    rclpy.spin_until_future_complete(node, f, timeout_sec=timeout)
    return f.result() if f.done() else None


def activate(node, names):
    from lifecycle_msgs.srv import ChangeState
    for n in names:
        c = node.create_client(ChangeState, f"/{n}/change_state")
        if not c.wait_for_service(60.0):
            raise SystemExit(f"no lifecycle service of {n}")
        for t in (1, 3):                                                         # configure, activate
            r = ChangeState.Request()
            r.transition.id = t
            a = call(node, c, r, 60.0)
            if a is None or not a.success:
                raise SystemExit(f"{n}: lifecycle transition {t} failed")


def replay(d, rate, names):
    from builtin_interfaces.msg import Time
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import Odometry
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import LaserScan
    from tf2_msgs.msg import TFMessage
    from rclpy.qos import DurabilityPolicy, QoSProfile
    z = np.load(d / "run.npz")
    odom, scans, idx, dt = z["odom"], z["scans"], z["idx"], float(z["dt"])
    node = Node("p5_replay")
    pc, pt = node.create_publisher(Clock, "/clock", 10), node.create_publisher(TFMessage, "/tf", 100)
    ps, po = node.create_publisher(LaserScan, "/scan", 10), node.create_publisher(Odometry, "/odom", 10)
    st = node.create_publisher(TFMessage, "/tf_static", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    last = [None]

    def on_tf(m):
        for t in m.transforms:
            if t.header.frame_id.strip("/") == "map" and t.child_frame_id.strip("/") == "odom":
                q = t.transform.rotation
                last[0] = (t.transform.translation.x, t.transform.translation.y,
                           2 * np.arctan2(q.z, q.w))
    node.create_subscription(TFMessage, "/tf", on_tf, 100)
    t0 = 1000.0
    stamp = lambda t: Time(sec=int(t), nanosec=int(round((t - int(t)) * 1e9)) % 1000000000)

    def tf(parent, child, p, t):
        m = TransformStamped()
        m.header.stamp, m.header.frame_id, m.child_frame_id = stamp(t), parent, child
        m.transform.translation.x, m.transform.translation.y = float(p[0]), float(p[1])
        m.transform.rotation = yaw_q(p[2])
        return m
    st.publish(TFMessage(transforms=[tf("base_link", "laser", (0, 0, 0), t0)]))
    pc.publish(Clock(clock=stamp(t0)))
    activate(node, names)
    end = time.time() + 60
    while node.count_subscribers("/scan") < 1 and time.time() < end:
        pc.publish(Clock(clock=stamp(t0)))
        rclpy.spin_once(node, timeout_sec=0.1)
    if node.count_subscribers("/scan") < 1:
        raise SystemExit("nobody subscribes to /scan")
    for _ in range(20):
        rclpy.spin_once(node, timeout_sec=0.05)
    where = {int(k): j for j, k in enumerate(idx)}
    est, wall = np.full((len(idx), 3), np.nan), time.time()
    for k in range(len(odom)):
        t = t0 + 1 + k * dt
        pc.publish(Clock(clock=stamp(t)))
        pt.publish(TFMessage(transforms=[tf("odom", "base_link", odom[k], t)]))
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = stamp(t), "odom", "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y = float(odom[k][0]), float(odom[k][1])
        o.pose.pose.orientation = yaw_q(odom[k][2])
        po.publish(o)
        if k in where:
            m = LaserScan(angle_min=-np.pi, angle_max=np.pi - 2 * np.pi / 360, angle_increment=2 * np.pi / 360,
                          scan_time=0.1, range_min=0.1, range_max=12.0)
            m.header.stamp, m.header.frame_id = stamp(t), "laser"
            m.ranges = scans[where[k]].astype(float).tolist()
            ps.publish(m)
        while True:                                                              # real-time factor = rate
            left = wall + (k + 1) * dt / rate - time.time()
            rclpy.spin_once(node, timeout_sec=max(0.0, min(left, 0.02)))
            if left <= 0:
                break
        if k in where and last[0] is not None:
            est[where[k]] = last[0]                                              # online estimate, no smoothing afterwards
    np.save(d / "map_odom.npy", est)


def plan(d, names):
    from nav2_msgs.action import ComputePathToPose
    from rclpy.action import ActionClient
    from geometry_msgs.msg import PoseStamped
    prob = json.loads((d / "problems.json").read_text())
    node = Node("p5_plan")
    activate(node, names)
    ac = ActionClient(node, ComputePathToPose, "compute_path_to_pose")
    if not ac.wait_for_server(60.0):
        raise SystemExit("no planner action server")
    end = time.time() + 3
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)

    def ps(p):
        m = PoseStamped()
        m.header.frame_id = "map"
        m.pose.position.x, m.pose.position.y, m.pose.orientation = float(p[0]), float(p[1]), yaw_q(p[2])
        return m
    out = []
    for s, g in prob:
        r, t0 = ComputePathToPose.Goal(goal=ps(g), start=ps(s), planner_id="GridBased", use_start=True), time.time()
        f = ac.send_goal_async(r)
        rclpy.spin_until_future_complete(node, f, timeout_sec=20)
        path = []
        if f.done() and f.result().accepted:
            h = f.result().get_result_async()
            rclpy.spin_until_future_complete(node, h, timeout_sec=20)
            if h.done() and h.result().status == 4:                              # succeeded
                path = [(p.pose.position.x, p.pose.position.y, 2 * np.arctan2(p.pose.orientation.z, p.pose.orientation.w))
                        for p in h.result().result.path.poses]
        out.append(dict(path=path, sec=time.time() - t0))
    (d / "plans.json").write_text(json.dumps(out))


def moveit(d):
    from geometry_msgs.msg import Pose
    from moveit_msgs.msg import CollisionObject, Constraints, JointConstraint, PlanningScene
    from moveit_msgs.srv import ApplyPlanningScene, GetMotionPlan
    from shape_msgs.msg import SolidPrimitive
    prob = json.loads((d / "problems.json").read_text())
    node = Node("p5_moveit")
    sc, mp = node.create_client(ApplyPlanningScene, "/apply_planning_scene"), \
        node.create_client(GetMotionPlan, "/plan_kinematic_path")
    if not sc.wait_for_service(90.0) or not mp.wait_for_service(30.0):
        raise SystemExit("no move_group services")
    J = [f"j{i + 1}" for i in range(6)]
    out = []
    for p in prob:
        s = PlanningScene(is_diff=True)
        for k, (x, y, z, r) in enumerate(p["spheres"]):
            o = CollisionObject(id=f"s{k}", operation=CollisionObject.ADD)
            o.header.frame_id = "world"
            o.primitives = [SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[r])]
            q = Pose()
            q.position.x, q.position.y, q.position.z, q.orientation.w = x, y, z, 1.0
            o.primitive_poses = [q]
            s.world.collision_objects.append(o)
        r = ApplyPlanningScene.Request(scene=s)
        a = call(node, sc, r, 20)
        if a is None or not a.success:
            raise SystemExit("planning scene rejected")
        q = GetMotionPlan.Request()
        m = q.motion_plan_request
        m.group_name, m.num_planning_attempts, m.allowed_planning_time = "arm", 1, 5.0
        m.max_velocity_scaling_factor = m.max_acceleration_scaling_factor = 0.5
        m.start_state.joint_state.name, m.start_state.joint_state.position = J, [float(v) for v in p["start"]]
        m.goal_constraints = [Constraints(joint_constraints=[JointConstraint(
            joint_name=n, position=float(v), tolerance_above=1e-3, tolerance_below=1e-3, weight=1.0)
            for n, v in zip(J, p["goal"])])]
        t0 = time.time()
        a = call(node, mp, q, 30)
        way, code = [], None
        if a is not None:
            code = a.motion_plan_response.error_code.val
            tr = a.motion_plan_response.trajectory.joint_trajectory
            if code == 1:
                k = [tr.joint_names.index(n) for n in J]
                way = [[pt.positions[i] for i in k] for pt in tr.points]
        out.append(dict(way=way, code=code, sec=time.time() - t0))
    (d / "plans.json").write_text(json.dumps(out))


if __name__ == "__main__":
    rclpy.init()
    mode, d = sys.argv[1], Path(sys.argv[2])
    if mode == "replay":
        replay(d, float(sys.argv[3]), sys.argv[4:])
    elif mode == "plan":
        plan(d, sys.argv[3:])
    else:
        moveit(d)
    print("WORKER_OK", flush=True)
    import os
    os._exit(0)                                                                  # skip slow DDS shutdown
