# MuJoCo example: DMP from a recorded demonstration on a PAL TIAGo

This example runs the learning-from-demonstration pipeline of this repository
without ROS, in the MuJoCo simulator, on the robot the package was written
for.

1. It reads a demonstration recorded on the TIAGo arm from a bag file shipped
   in this repository (`dmp_package/movement_new.bag`, topic `/joint_states`,
   joints `arm_1_joint` .. `arm_7_joint`, 404 samples).
2. It learns a joint-space DMP from it (K = 100, D = 20, dt = 0.02 s, the
   values used in `dmp_package/scripts/functions/dmp_generation.py`).
3. It plans with the DMP twice and executes both plans on the TIAGo model of
   MuJoCo Menagerie (`pal_tiago`), on the same seven arm joints:
   - rollout 1 goes to the demonstrated goal,
   - rollout 2 goes to a new goal, by default shifted by (-0.10, -0.20, 0.00) m
     at the end effector (about 0.22 m away).
4. It measures the distance between the end effector and each goal at the end
   of the simulation, prints `RESULT: PASS` or `RESULT: FAIL`, and exits with
   status 0 or 1.

The mobile base is fixed to the world and the wheels are not driven. Torso,
head and gripper fingers are held at the values of the first sample of the
bag (for `movement_new.bag`: torso 0.300 m).

`demo.mp4` is a recording of one run. The green sphere is the demonstrated
goal, the orange sphere is the new goal, and the dotted lines are the
end-effector paths of the two rollouts.

## Run

```
pip install -r mujoco_example/requirements.txt
python mujoco_example/run.py
```

Python 3 is required (tested with Python 3.11, mujoco 4.0.1, numpy 2.4.6,
robot_descriptions 3.4.0 on macOS). On first use `robot_descriptions` clones
MuJoCo Menagerie into its cache (`~/.cache/robot_descriptions`); this needs
`git`, a network connection, about 2 GB of disk space and took about one
minute in a test. After that the run is headless and takes a few seconds.

Options:

| Option | Meaning |
| --- | --- |
| `--record out.mp4` | write a video of both rollouts (needs imageio, imageio-ffmpeg; opencv is used for the text labels if installed) |
| `--view` | open the interactive viewer and run in real time. On macOS start it with `mjpython mujoco_example/run.py --view`; on Linux plain `python` is enough |
| `--goal-offset DX DY DZ` | shift of the new end-effector goal relative to the demonstrated one, in metres |
| `--tol T` | end-effector tolerance in metres (default 0.01) |
| `--bag FILE` | another ROS1 bag with a `/joint_states` demonstration (see "Other bags") |

## Expected output

```
[demo ] dmp_package/movement_new.bag
[demo ] 404 points x 7 joints (arm_1_joint .. arm_7_joint), dt = 0.02 s
[learn] K = 100, D = 20, tau = 8.06 s, 404 forcing samples per joint
[learn] forcing terms vs. movement_new.bag.yaml: max abs difference 2.58e-11 -> match
[model] TIAGo, base fixed, held at the bag's first sample: torso_lift = 0.300, head_1 = -0.041, head_2 = -0.509, gripper_left_finger = 0.044, gripper_right_finger = 0.044
[demo ] within the joint limits of the model: True (smallest margin 0.0052 rad, arm_1_joint)
[plan 1] demonstrated goal: 209 points, 10.40 s, final joint error 0.0097 rad (threshold 0.01), within joint limits: True (margin 0.0052 rad, arm_1_joint)
[plan 1] max deviation from the demonstration: 0.0575 rad
[sim  1] end-effector goal [ 0.9427 -0.0209  0.8851], reached [ 0.9453 -0.0158  0.8858], error 5.78 mm (tracking error to the last plan point 0.04 mm), arm contacts: 0
[plan 2] new goal: 212 points, 10.55 s, final joint error 0.0099 rad (threshold 0.01), within joint limits: True (margin 0.0052 rad, arm_1_joint)
[sim  2] end-effector goal [ 0.8427 -0.2209  0.8851], reached [ 0.8475 -0.216   0.8856], error 6.80 mm (tracking error to the last plan point 0.03 mm), arm contacts: 0

Distance between the two goals: 223.6 mm
  demonstrated goal  end-effector error   5.78 mm  (tolerance 10.0 mm)  ok
  new goal           end-effector error   6.80 mm  (tolerance 10.0 mm)  ok
RESULT: PASS
```

Positions are in the base frame of the robot (origin on the floor under the
base, x forward, z up). The "end effector" is a point between the gripper
fingers, 0.22 m along the axis of `arm_7_link`.

The run passes when the learned forcing terms equal the ones stored in
`movement_new.bag.yaml` and when, for both rollouts, the plan converged to
the joint goal (0.01 rad per joint), stayed inside the joint limits of the
model, the arm touched nothing, and the simulated end effector finished
within 10 mm of the goal position.

The remaining 6 to 7 mm come from the planner, not from the simulation: the
plan stops as soon as every joint is within 0.01 rad of the goal, which is the
default `goal_thresh` of `getPlan` in this repository.

## Other bags

Results with the other bags of the repository (`--bag ...`):

| Bag | Demonstration within the model's joint limits | Result |
| --- | --- | --- |
| `dmp_package/movement_new.bag` | yes (closest: `arm_1_joint`, 0.005 rad from its upper limit at the start) | PASS |
| `dmp_package/wave.bag` | yes (closest: `arm_7_joint`, 0.020 rad) | FAIL: the DMP plan overshoots the `arm_7_joint` lower limit by 0.017 rad in both rollouts. The end-effector errors are 4.6 mm and 4.4 mm |
| `dmp_package/bags/serving.bag` | no: `arm_3_joint` reaches 1.908 rad, the model's upper limit is 1.571 rad | not simulated, exit status 1 |

## What comes from the repository and what is new

Used from the repository:

- The demonstration data: `dmp_package/movement_new.bag` (or another bag
  given with `--bag`). The arm joint values are used as recorded, on the
  joints of the same name.
- `dmp_package/movement_new.bag.yaml`, the DMP that the original ROS pipeline
  computed from that bag. The forcing terms learned here are compared with
  the ones stored in this file; they agree to about 1e-11.
- The parameters and the processing steps of `gestureGeneration` in
  `dmp_package/scripts/functions/dmp_generation.py`. Ported to Python 3:
  `loadGestureFromBagJointStates` together with `getNamesAndMsgList` (joint
  selection, fixed dt = 0.02 s, K = 100, D = 2 sqrt(K), first and last sample
  as start and goal), and the defaults of `getPlan` (zero start velocity,
  dt = 0.05 s, one integration step per point, goal threshold 0.01 rad).

Written for this example:

- `dmp.py`. The repository does not contain the DMP equations. Its scripts
  call the services `learn_dmp_from_demo` and `get_dmp_plan` of the external
  ROS `dmp` package (`dmp_server`). `dmp.py` re-implements what these two
  services compute, in numpy. The learning part is checked against
  `movement_new.bag.yaml` as described above. For the planning part there is
  no reference output in the repository, so it is only checked by its result
  (convergence to the goal and closeness to the demonstration).
- `rosbag_reader.py`, a small reader for uncompressed ROS1 bags that decodes
  `sensor_msgs/JointState`, so that no ROS installation is needed.
- `run.py`: model setup, inverse kinematics for the new goal, simulation,
  check and video.

## Limits

- The robot model is the TIAGo of MuJoCo Menagerie, not the model or the
  controllers of the real robot. Its joint limits differ from what was
  recorded in `serving.bag` (see above).
- The base is fixed by removing its free joint; the robot does not drive.
  Torso, head and gripper stay at the first sample of the bag.
- The DMP is a joint-space DMP, as in the original package. The new goal is
  given as an end-effector position and converted to a joint goal with a
  position-only inverse kinematics solver; the end-effector orientation at
  the new goal is not controlled.
- The demonstration in `movement_new.bag` starts 0.005 rad from the upper
  limit of `arm_1_joint`, and the DMP does not know about joint limits. Many
  other goal offsets therefore produce a plan that leaves the limits and are
  reported as FAIL, for example `--goal-offset -0.10 0.15 0.10`.
- `getPlan` in the repository uses `tau = demo duration - 1 s`. Here `tau` is
  the demonstration duration.
- The planner integrates with explicit Euler steps of 0.05 s, as the default
  of the original pipeline. The reproduction of the demonstration by
  rollout 1 is therefore approximate (largest joint deviation 0.058 rad).
- Execution uses the position actuators of the Menagerie model. Gravity and
  Coriolis forces on the arm, torso, head and gripper joints are compensated
  in the script. Without this compensation the PD actuators sag (the torso by
  about 5 mm) and the end-effector error grows to 11 to 13 mm. On the real
  TIAGo the plan was sent to `play_motion` instead.
- There are no objects in the scene and no grasping.
- The original ROS nodes (`dmp_service.py`, `dmp_training.py`, the
  reinforcement-learning scripts) are not exercised by this example.
- Only bags with uncompressed chunks can be read.
