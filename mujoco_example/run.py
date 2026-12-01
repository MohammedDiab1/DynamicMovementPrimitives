#!/usr/bin/env python3
"""Learn a DMP from a demonstration shipped in this repository and replay it
on a PAL TIAGo in MuJoCo, once to the demonstrated goal and once to a new
goal. Exits with status 0 if the end effector reaches both goals within the
tolerance, 1 otherwise.

    python mujoco_example/run.py
    python mujoco_example/run.py --record out.mp4
    mjpython mujoco_example/run.py --view        (macOS; plain python on Linux)
"""
import argparse
import contextlib
import importlib
import os
import re
import sys
import time

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dmp                                      # noqa: E402
from rosbag_reader import read_joint_states     # noqa: E402

REPO = os.path.dirname(HERE)
DEFAULT_BAG = os.path.join(REPO, "dmp_package", "movement_new.bag")

# Values used by gestureGeneration in dmp_package/scripts/functions/dmp_generation.py
ARM_JOINTS = ["arm_%d_joint" % i for i in range(1, 8)]   # TIAGo arm, 7 joints
DEMO_DT = 0.02           # loadGestureFromBagJointStates: dt
K_GAIN = 100.0           # loadGestureFromBagJointStates: K
D_GAIN = 2.0 * np.sqrt(K_GAIN)
PLAN_DT = 0.05           # getPlan: default dt
INTEGRATE_ITER = 1       # getPlan: default integrate_iter
GOAL_THRESH = 0.01       # getPlan: default goal_thresh, rad per joint

# Joints of the bag that are not part of the DMP but exist in the model. They
# are held at the value of the first bag sample. The wheels are not driven and
# the base is fixed to the world.
HELD_JOINTS = ["torso_lift_joint", "head_1_joint", "head_2_joint",
               "gripper_left_finger_joint", "gripper_right_finger_joint"]
ACTUATOR_OF = {"torso_lift_joint": "torso_lift_joint_position",
               "head_1_joint": "head_1_joint_position",
               "head_2_joint": "head_2_joint_position",
               "gripper_left_finger_joint": "gripper_left_finger_position",
               "gripper_right_finger_joint": "gripper_right_finger_position"}
ACTUATOR_OF.update({"arm_%d_joint" % i: "arm_position_%d_position" % i
                    for i in range(1, 8)})
TCP_OFFSET = [0.0, 0.0, 0.22]     # point between the fingers, in the arm_7_link frame
SETTLE_TIME = 1.0                 # s, hold the last plan point before measuring


# --------------------------------------------------------------------------
# Demonstration
# --------------------------------------------------------------------------
def load_gesture_from_bag_joint_states(bag_path, joints):
    """Port of gestureGeneration.loadGestureFromBagJointStates and
    getNamesAndMsgList: collect the positions of `joints` from every
    /joint_states message of the bag, in order."""
    messages = read_joint_states(bag_path, "/joint_states")
    traj = []
    for msg in messages:
        traj.append([msg["position"][msg["name"].index(j)] for j in joints])
    if len(traj) < 3:
        raise SystemExit("no usable /joint_states messages in %s" % bag_path)
    return np.array(traj), messages[0]


def stored_f_targets(yaml_path, n_dims):
    """Read the f_targets tuples of the DMPs that the original ROS pipeline
    saved next to the bag (movement_new.bag.yaml). The file contains ROS
    python object tags, so it is scanned with a regular expression instead
    of a YAML loader. Returns (n_points, n_dims) or None."""
    if not os.path.exists(yaml_path):
        return None
    with open(yaml_path) as fh:
        text = fh.read()
    tuples = re.findall(r"!!python/tuple \[([^\]]*)\]", text)
    arrays = [np.array([float(v) for v in t.split(",") if v.strip()]) for t in tuples]
    # Per DMPData: weights (empty), f_domain, f_targets.
    if len(arrays) < 3 * n_dims:
        return None
    return np.stack([arrays[3 * d + 2] for d in range(n_dims)], axis=1)


# --------------------------------------------------------------------------
# MuJoCo model
# --------------------------------------------------------------------------
def tiago_mjcf_path():
    """Path of the single-arm TIAGo scene in MuJoCo Menagerie.

    robot_descriptions has no module for this model, but its module for the
    dual-arm TIAGo++ clones the same Menagerie repository into the cache
    (on first use) and `pal_tiago` is the directory next to it."""
    dual = importlib.import_module("robot_descriptions.tiago++_mj_description")
    path = os.path.join(os.path.dirname(dual.PACKAGE_PATH), "pal_tiago",
                        "scene_position.xml")
    if not os.path.exists(path):
        raise SystemExit("%s not found; update robot_descriptions" % path)
    return path


def build_model(held):
    """TIAGo with a fixed base. `held` maps joint names to constant values."""
    spec = mujoco.MjSpec.from_file(tiago_mjcf_path())
    # Fix the mobile base: remove its free joint (and the keyframe that
    # refers to it) and put the base and the floor of the scene at z = 0.
    for key in list(spec.keys):
        spec.delete(key)
    spec.delete(spec.joint("reference"))
    spec.geom("floor").pos = [0, 0, 0]
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 480
    spec.body("arm_7_link").add_site(name="tcp", pos=TCP_OFFSET, size=[0.005, 0, 0])
    for name, rgba in (("goal_demo", [0.1, 0.8, 0.2, 1]),
                       ("goal_new", [1.0, 0.5, 0.0, 1])):
        body = spec.worldbody.add_body(name=name, mocap=True, pos=[0, 0, -1])
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.025, 0, 0],
                      rgba=rgba, contype=0, conaffinity=0)
    model = spec.compile()

    ids = {
        "qadr": np.array([model.joint(j).qposadr[0] for j in ARM_JOINTS]),
        "dadr": np.array([model.joint(j).dofadr[0] for j in ARM_JOINTS]),
        "act": np.array([model.actuator(ACTUATOR_OF[j]).id for j in ARM_JOINTS]),
        "tcp": model.site("tcp").id,
        "lo": np.array([model.joint(j).range[0] for j in ARM_JOINTS]),
        "hi": np.array([model.joint(j).range[1] for j in ARM_JOINTS]),
        "mocap": {n: model.body(n).mocapid[0] for n in ("goal_demo", "goal_new")},
        "held_qadr": np.array([model.joint(j).qposadr[0] for j in held], dtype=int),
        "held_act": np.array([model.actuator(ACTUATOR_OF[j]).id for j in held], dtype=int),
        "held_val": np.array([held[j] for j in held]),
        # dofs that get gravity compensation: arm and held joints
        "comp": np.array([model.joint(j).dofadr[0] for j in ARM_JOINTS + list(held)]),
        "arm_bodies": {model.body("arm_%d_link" % i).id for i in range(1, 8)}
                      | {model.body("gripper_left_finger_link").id,
                         model.body("gripper_right_finger_link").id},
    }
    return model, ids


def limit_margin(ids, q):
    """Smallest distance to a joint limit over a trajectory (negative when a
    limit is exceeded) and the name of the joint where it occurs."""
    m = np.minimum(q - ids["lo"], ids["hi"] - q).reshape(-1, len(ARM_JOINTS)).min(axis=0)
    j = int(np.argmin(m))
    return float(m[j]), ARM_JOINTS[j]


def reset(model, data, ids, q_arm):
    mocap_pos = data.mocap_pos.copy()        # goal markers
    mujoco.mj_resetData(model, data)
    data.mocap_pos[:] = mocap_pos
    data.qpos[ids["held_qadr"]] = ids["held_val"]
    data.ctrl[ids["held_act"]] = ids["held_val"]
    data.qpos[ids["qadr"]] = q_arm
    data.ctrl[ids["act"]] = q_arm
    mujoco.mj_forward(model, data)


def arm_contacts(model, data, ids):
    """Number of active contacts that involve an arm or gripper body."""
    n = 0
    for c in data.contact[:data.ncon]:
        if c.dist < 0 and (model.geom_bodyid[c.geom1] in ids["arm_bodies"]
                           or model.geom_bodyid[c.geom2] in ids["arm_bodies"]):
            n += 1
    return n


def forward_tcp(model, ids, q):
    data = mujoco.MjData(model)
    reset(model, data, ids, q)
    return data.site_xpos[ids["tcp"]].copy()


def solve_ik(model, ids, target, q_init, iters=200, damping=1e-2, tol=1e-5):
    """Position-only damped least squares IK for the tcp site."""
    data = mujoco.MjData(model)
    reset(model, data, ids, q_init)
    q = np.array(q_init, dtype=float)
    jacp = np.zeros((3, model.nv))
    err = np.inf
    for _ in range(iters):
        data.qpos[ids["qadr"]] = q
        mujoco.mj_forward(model, data)
        e = target - data.site_xpos[ids["tcp"]]
        err = np.linalg.norm(e)
        if err < tol:
            break
        mujoco.mj_jacSite(model, data, jacp, None, ids["tcp"])
        J = jacp[:, ids["dadr"]]
        dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(3), e)
        q = np.clip(q + dq, ids["lo"], ids["hi"])
    return q, err


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------
class Recorder:
    """Offscreen camera that collects frames at a fixed rate."""

    def __init__(self, model, fps=20):
        self.renderer = mujoco.Renderer(model, height=480, width=640)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.4, -0.1, 0.8]
        self.cam.distance = 2.0
        self.cam.azimuth = 140
        self.cam.elevation = -20
        self.fps = fps
        self.frames = []
        try:
            import cv2
            self.cv2 = cv2
        except ImportError:
            self.cv2 = None

    def capture(self, data, trace, label):
        self.renderer.update_scene(data, self.cam)
        scene = self.renderer.scene
        for pos, rgba in trace:
            if scene.ngeom >= scene.maxgeom:
                break
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                np.array([0.006, 0, 0]), np.asarray(pos, float),
                                np.eye(3).flatten(), np.asarray(rgba, np.float32))
            scene.ngeom += 1
        frame = self.renderer.render().copy()
        if self.cv2 is not None:
            for i, line in enumerate(label):
                self.cv2.putText(frame, line, (12, 26 + 22 * i),
                                 self.cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                                 self.cv2.LINE_AA)
        self.frames.append(frame)

    def save(self, path):
        import imageio
        with imageio.get_writer(path, fps=self.fps, codec="libx264", quality=None,
                                macro_block_size=16,
                                output_params=["-crf", "30"]) as w:
            for f in self.frames:
                w.append_data(f)


def execute_plan(model, data, ids, times, positions, recorder=None, viewer=None,
                 trace=None, trace_rgba=(0, 0, 0, 1), label=()):
    """Track a joint-space plan with the TIAGo arm position actuators.

    The plan (PLAN_DT spacing) is linearly interpolated to the simulation
    time step. Gravity and Coriolis forces on the arm and on the held joints
    are compensated (the model's actuators are plain PD position servos).
    After the last plan point the command is held for SETTLE_TIME. Returns the final tcp position, the final joint positions
    and the largest number of simultaneous arm contacts seen.
    """
    # The passive viewer renders from another thread; hold its lock whenever
    # the simulation state is changed.
    lock = viewer.lock if viewer is not None else contextlib.nullcontext
    with lock():
        reset(model, data, ids, positions[0])
    max_contacts = 0

    t_end = times[-1] + SETTLE_TIME
    next_frame = 0.0
    next_trace = 0.0
    wall0 = time.time()
    while data.time < t_end:
        with lock():
            q_cmd = np.array([np.interp(data.time, times, positions[:, j]) for j in range(7)])
            data.ctrl[ids["act"]] = q_cmd
            data.qfrc_applied[ids["comp"]] = data.qfrc_bias[ids["comp"]]
            mujoco.mj_step(model, data)
        max_contacts = max(max_contacts, arm_contacts(model, data, ids))
        if trace is not None and data.time >= next_trace:
            trace.append((data.site_xpos[ids["tcp"]].copy(), trace_rgba))
            next_trace += 0.1
        if recorder is not None and data.time >= next_frame:
            recorder.capture(data, trace or [], label)
            next_frame += 1.0 / recorder.fps
        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.sync()
            lag = data.time - (time.time() - wall0)
            if lag > 0:
                time.sleep(lag)
    return (data.site_xpos[ids["tcp"]].copy(), data.qpos[ids["qadr"]].copy(),
            max_contacts)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bag", default=DEFAULT_BAG,
                    help="ROS1 bag with a /joint_states demonstration "
                         "(default: dmp_package/movement_new.bag)")
    ap.add_argument("--goal-offset", type=float, nargs=3, default=[-0.10, -0.20, 0.0],
                    metavar=("DX", "DY", "DZ"),
                    help="shift of the new end-effector goal relative to the "
                         "demonstrated one, metres (default: -0.10 -0.20 0.00)")
    ap.add_argument("--tol", type=float, default=0.01,
                    help="end-effector position tolerance, metres (default: 0.01)")
    ap.add_argument("--record", metavar="OUT.mp4", help="write a video of both rollouts")
    ap.add_argument("--view", action="store_true",
                    help="show the interactive viewer (macOS: run with mjpython)")
    args = ap.parse_args()
    np.set_printoptions(precision=4, suppress=True)

    # 1. Demonstration from the repository's bag ---------------------------
    demo, first_msg = load_gesture_from_bag_joint_states(args.bag, ARM_JOINTS)
    print("[demo ] %s" % os.path.relpath(args.bag, REPO))
    print("[demo ] %d points x %d joints (%s .. %s), dt = %.2f s"
          % (demo.shape[0], demo.shape[1], ARM_JOINTS[0], ARM_JOINTS[-1], DEMO_DT))

    # 2. Learn the DMP ------------------------------------------------------
    model_dmp = dmp.learn_from_demo(demo, DEMO_DT, K_GAIN, D_GAIN)
    print("[learn] K = %.0f, D = %.0f, tau = %.2f s, %d forcing samples per joint"
          % (K_GAIN, D_GAIN, model_dmp["tau"], len(model_dmp["f_domain"])))
    ok = True
    ref = stored_f_targets(args.bag + ".yaml", demo.shape[1])
    if ref is not None and ref.shape == model_dmp["f_targets"].shape:
        diff = np.abs(ref - model_dmp["f_targets"]).max()
        same = diff < 1e-6
        ok &= same
        print("[learn] forcing terms vs. %s: max abs difference %.2e -> %s"
              % (os.path.basename(args.bag) + ".yaml", diff,
                 "match" if same else "MISMATCH"))
    else:
        print("[learn] no stored DMP next to the bag, cross-check skipped")

    # 3. TIAGo model -------------------------------------------------------
    # The demonstration is used as recorded, on the same joints. Torso, head
    # and gripper are held at the first sample of the bag.
    held = {}
    for j in HELD_JOINTS:
        if j in first_msg["name"]:
            held[j] = first_msg["position"][first_msg["name"].index(j)]
    model, ids = build_model(held)
    data = mujoco.MjData(model)
    print("[model] TIAGo, base fixed, held at the bag's first sample: "
          + ", ".join("%s = %.3f" % (j.replace("_joint", ""), v) for j, v in held.items()))
    q_start = demo[0]
    margin, joint = limit_margin(ids, demo)
    print("[demo ] within the joint limits of the model: %s (smallest margin "
          "%.4f rad, %s)" % (margin >= 0, margin, joint))
    if margin < 0:
        raise SystemExit("the demonstration leaves the joint limits of the model, "
                         "not simulated")
    q_goal_demo = demo[-1]
    ee_goal_demo = forward_tcp(model, ids, q_goal_demo)
    ee_goal_new = ee_goal_demo + np.array(args.goal_offset)
    q_goal_new, ik_err = solve_ik(model, ids, ee_goal_new, q_goal_demo)
    if ik_err > 1e-3:
        raise SystemExit("new goal %s is not reachable (IK error %.3f m); "
                         "choose a smaller --goal-offset" % (ee_goal_new, ik_err))
    data.mocap_pos[ids["mocap"]["goal_demo"]] = ee_goal_demo
    data.mocap_pos[ids["mocap"]["goal_new"]] = ee_goal_new

    rollouts = [
        ("demonstrated goal", q_goal_demo, ee_goal_demo, (0.1, 0.6, 0.2, 1.0)),
        ("new goal", q_goal_new, ee_goal_new, (0.9, 0.4, 0.0, 1.0)),
    ]

    recorder = Recorder(model) if args.record else None
    viewer = None
    if args.view:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(model, data)

    # 4. Plan with the DMP and execute -------------------------------------
    trace = []
    results = []
    for k, (name, q_goal, ee_goal, rgba) in enumerate(rollouts, 1):
        times, plan, _, at_goal = dmp.generate_plan(
            model_dmp, q_start, q_goal, dt=PLAN_DT,
            integrate_iter=INTEGRATE_ITER, goal_thresh=GOAL_THRESH)
        plan_err = np.abs(plan[-1] - q_goal).max()
        margin, joint = limit_margin(ids, plan)
        in_limits = margin >= 0
        print("[plan %d] %s: %d points, %.2f s, final joint error %.4f rad "
              "(threshold %.2f), within joint limits: %s (margin %.4f rad, %s)"
              % (k, name, len(times), times[-1], plan_err, GOAL_THRESH, in_limits,
                 margin, joint))
        if k == 1:
            n = min(len(plan), int(round(model_dmp["tau"] / PLAN_DT)) + 1)
            ref_t = np.minimum(times[:n], model_dmp["tau"])
            ref_q = np.stack([np.interp(ref_t, DEMO_DT * np.arange(len(demo)),
                                        demo[:, j]) for j in range(7)], axis=1)
            print("[plan 1] max deviation from the demonstration: %.4f rad"
                  % np.abs(plan[:n] - ref_q).max())

        label = ("Rollout %d: DMP to the %s" % (k, name),
                 "green = demonstrated goal, orange = new goal")
        ee, q_final, contacts = execute_plan(model, data, ids, times, plan, recorder,
                                             viewer, trace, rgba, label)
        ee_err = float(np.linalg.norm(ee - ee_goal))
        reasons = [text for bad, text in (
            (not at_goal, "plan did not converge"),
            (not in_limits, "plan leaves the joint limits"),
            (contacts > 0, "arm in contact"),
            (ee_err > args.tol, "end effector outside the tolerance")) if bad]
        ok &= not reasons
        results.append((name, ee_err, reasons))
        track_err = float(np.linalg.norm(ee - forward_tcp(model, ids, plan[-1])))
        print("[sim  %d] end-effector goal %s, reached %s, error %.2f mm "
              "(tracking error to the last plan point %.2f mm), arm contacts: %d"
              % (k, ee_goal, ee, 1000 * ee_err, 1000 * track_err, contacts))

    if viewer is not None:
        viewer.close()
    if recorder is not None:
        recorder.save(args.record)
        print("[video] wrote %s (%d frames)" % (args.record, len(recorder.frames)))

    print()
    print("Distance between the two goals: %.1f mm"
          % (1000 * np.linalg.norm(ee_goal_new - ee_goal_demo)))
    for name, err, reasons in results:
        print("  %-18s end-effector error %6.2f mm  (tolerance %.1f mm)  %s"
              % (name, 1000 * err, 1000 * args.tol,
                 "FAILED: " + ", ".join(reasons) if reasons else "ok"))
    print("RESULT: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
