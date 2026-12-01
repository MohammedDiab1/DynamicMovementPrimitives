# DynamicMovementPrimitives

Learning from demonstration with Dynamic Movement Primitives (DMPs) for the arm
of a PAL TIAGo robot. The repository contains a ROS 1 package, `dmp_package`,
that records a demonstrated arm motion, learns a DMP from it and replays the
motion towards a different joint goal, and a standalone MuJoCo example that
runs the same pipeline without ROS. It is intended for people working on
imitation learning for robot arms, in particular with TIAGo.

## Quick start

The MuJoCo example needs only Python 3 and runs on a simulated PAL TIAGo. From
a fresh clone:

```
python3 -m venv .venv
.venv/bin/pip install -r mujoco_example/requirements.txt
.venv/bin/python mujoco_example/run.py
```

The script reads the demonstration recorded in `dmp_package/movement_new.bag`,
learns a DMP from it, and replays it on the simulated robot twice: once to the
demonstrated goal and once to a new goal about 0.22 m away. It prints the
end-effector error for both goals and exits with status 0 on `RESULT: PASS`
and 1 on `RESULT: FAIL`. The last lines of a run are:

```
Distance between the two goals: 223.6 mm
  demonstrated goal  end-effector error   5.78 mm  (tolerance 10.0 mm)  ok
  new goal           end-effector error   6.80 mm  (tolerance 10.0 mm)  ok
RESULT: PASS
```

On first use the robot model is downloaded: `robot_descriptions` clones
MuJoCo Menagerie into `~/.cache/robot_descriptions`, which needs `git`, a
network connection and about 2 GB of disk space. Later runs take a few
seconds.

- Recording of one run: [mujoco_example/demo.mp4](mujoco_example/demo.mp4)
- Details, options and limits: [mujoco_example/README.md](mujoco_example/README.md)

## Overview

A Dynamic Movement Primitive encodes one demonstrated trajectory as a
spring-damper system that is pulled towards a goal, plus a learned forcing
term that reproduces the shape of the demonstration. Once learned, the same
primitive can be started from a different position or sent to a different
goal, and the motion keeps its shape.

In this project the demonstration is a joint-space trajectory of the TIAGo
arm (`arm_1_joint` to `arm_7_joint`, in most scripts together with
`torso_lift_joint`), recorded from the `/joint_states` topic into a bag file.
The pipeline of the ROS package is:

1. Record a motion of the arm into a bag file
   (`dmp_package/scripts/dmp_training.py`).
2. Learn one DMP per joint from the bag. `dmp_package` does not implement the
   DMP equations itself; `gestureGeneration` in
   `dmp_package/scripts/functions/dmp_generation.py` calls the services of the
   external ROS `dmp` package (`dmp_server`).
3. Ask the `dmp` package for a plan from the current joint positions to a
   requested joint goal.
4. Write the plan to the parameter server as a `play_motion` motion and
   execute it on the robot through the `/play_motion` action
   (`dmp_package/scripts/dmp_service.py`, service `moveArm`).

The repository also contains experimental scripts that adjust the DMP weights
in a reset/step loop (`learning_model.py`, `initial_weights.py`), and helper
classes for MoveIt-based execution and kinematics
(`functions/dmp_execution.py`, `functions/kinematics_interface.py`).

## Repository layout

| Path | Content |
| --- | --- |
| `README.md`, `README.txt` | This file and the original plain-text notes |
| `dmp_package/` | The ROS 1 (catkin) package |
| `dmp_package/package.xml`, `dmp_package/CMakeLists.txt` | Package manifest and build file (the files ending in `~` are editor backups) |
| `dmp_package/msg/joints.msg` | Message with the positions of eight joints |
| `dmp_package/srv/` | Service definitions `dmpService.srv` and `dmpTrajectoryMotion.srv` |
| `dmp_package/launch/` | Launch files `dmp.launch`, `dmp_service.launch`, `dmp_training.launch`, `dmp_yaml_creator.launch` |
| `dmp_package/src/dmp.cpp` | Minimal C++ node `dmp` that only initialises ROS and idles |
| `dmp_package/scripts/` | Python 2 nodes: recording, DMP service, YAML creation, tests, weight-learning experiments |
| `dmp_package/scripts/functions/` | Shared classes: DMP generation, execution through MoveIt, kinematics services, helpers |
| `dmp_package/config/result.yaml` | A stored `play_motion` motion, loaded by `dmp_service.launch` |
| `dmp_package/movement_new.bag`, `dmp_package/wave.bag`, `dmp_package/bags/serving.bag` | Recorded `/joint_states` demonstrations |
| `dmp_package/movement_new.bag.yaml` | The DMP learned from `movement_new.bag`, as saved by `gestureGeneration` |
| `mujoco_example/` | Standalone Python 3 example on a simulated TIAGo (`run.py`, `dmp.py`, `rosbag_reader.py`, `requirements.txt`, `README.md`, `demo.mp4`) |

## Original system

### Requirements

The files in the repository show the following; versions are not stated
anywhere in the repository.

- ROS 1 with catkin. The scripts are written in Python 2 (`print` statements,
  `raw_input`), so a ROS 1 distribution that uses Python 2 is needed. The
  distribution is not named in the repository.
- A PAL TIAGo robot, real or simulated, that publishes `/joint_states` and
  runs the `/play_motion` action server with the controllers
  `arm_controller`, `head_controller`, `torso_controller` and
  `gripper_controller`.
- The ROS `dmp` package, which provides the `dmp_server` node and the services
  `learn_dmp_from_demo`, `set_active_dmp` and `get_dmp_plan`. The
  weight-learning scripts additionally use a service `train_dmp_weights` and a
  message `DMPWeights` from that package.
- ROS packages imported by the scripts but not declared in `package.xml`:
  `rosbag`, `sensor_msgs`, `geometry_msgs`, `actionlib`, `tf`, `moveit_msgs`,
  `control_msgs`, `play_motion_msgs`, `pal_interaction_msgs`.
- Python packages `numpy`, `scipy`, `matplotlib` and `yaml`; `gym` and `Box2D`
  for `learning_model.py` and `initial_weights.py`.
- Packages referred to but not part of this repository: `hackaton_arm`
  (motion definitions and `playmotion_movements.launch`), `rl_serving` (its
  `config/result.yaml` is loaded by `dmp_package/launch/dmp.launch`) and
  `tiago_task_manager` (usage example).

### Build

`dmp_package` is a catkin package: place it in the `src` directory of a catkin
workspace together with the `dmp` package and build the workspace. The build
generates the message and service types below and compiles the `dmp` node from
`src/dmp.cpp`.

### Imitation: training a movement

1. Define the type of movement in `movements.yaml`. File:

   ```
   hackaton_arm/config/movements.yaml
   ```

2. Save the defined trajectory in a rosparam:

   ```
   roslaunch hackaton_arm playmotion_movements.launch
   ```

   To check it, you can run `rosparam list /play_motion/motions/`.

3. In order to execute the trajectory, run:

   ```
   rosrun play_motion run_motion openDraw
   ```

   (or `serving_finished` instead of `openDraw`).

4. Train the movement by running:

   ```
   rosrun dmp_package dmp_training.py
   ```

   The script waits for Enter, records `/joint_states` until Enter is pressed
   again, writes the recording to `serving_hey.bag` in the working directory
   and plots the recorded joint trajectories.

### Executing the movement with a different position

Launch the service nodes:

```
roslaunch dmp dmp.launch
rosrun dmp_package dmp_service.py
```

Before running `dmp_service.py`, change the route of the `.bag` file (line
102). As written, it loads `<name>.bag` from the working directory, where
`<name>` is the `name` field of the service request.

Name of the service: `moveArm`. It learns a DMP from the bag, plans from the
current joint positions to the requested joints, stores the plan under
`/play_motion/motions/<name>` and sends it to `/play_motion`.

Example of how to use it in:

```
tiago_task_manager/src/tests/tiago_test.cpp
```

### Interfaces

Services and messages defined or provided by `dmp_package`:

| Name | Kind | Definition | Provided by |
| --- | --- | --- | --- |
| `moveArm` | service, `dmp_package/dmpService` | request `float64[] joints`, `string name`; empty response | `scripts/dmp_service.py` |
| `trajectory_motion` | service, `dmp_package/dmpTrajectoryMotion` | request `joints[] trajectory`; empty response | `scripts/dmp_trajectory_to_param.py` |
| `joints` | message | `float64[8] joint` | used by `dmpTrajectoryMotion` |

Launch files in `dmp_package/launch/`:

| File | Starts |
| --- | --- |
| `dmp_service.launch` | loads `dmp_package/config/result.yaml`, includes `dmp.launch` of the `dmp` package, starts `dmp_service.py` |
| `dmp_training.launch` | `dmp_training.py` |
| `dmp_yaml_creator.launch` | `dmp_server` of the `dmp` package and `dmp_yaml_creator.py` |
| `dmp.launch` | loads `config/result.yaml` of `rl_serving`, starts `dmp_server` and `dmp_main.py` |

External interfaces used by the scripts:

| Name | Kind | Used for |
| --- | --- | --- |
| `/joint_states` | topic, `sensor_msgs/JointState` | recording demonstrations, reading the current pose |
| `/play_motion` | action, `play_motion_msgs/PlayMotion` | executing the planned motion |
| `learn_dmp_from_demo`, `set_active_dmp`, `get_dmp_plan` | services of the `dmp` package | learning and planning |
| `train_dmp_weights`, `dmp_weights` | service and topic | weight-learning experiments |
| `/compute_ik`, `/compute_fk`, `/check_state_validity`, `/execute_kinematic_path` | MoveIt services | `functions/dmp_execution.py`, `functions/kinematics_interface.py` |

## Status and limitations

- The MuJoCo example was verified on 1 December 2026 from a fresh clone in a clean virtual environment (macOS arm64, Python 3.11, mujoco 4.1.0, installed from `mujoco_example/requirements.txt`): the headless run and the `--record` run both pass. With the viewer (`mjpython mujoco_example/run.py --view`) it passed in 18 of 21 runs. In three runs during an unattended session the second rollout ended far from its goal; this was not reproduced in later runs and the cause was not identified. The headless run is the reference check.
- This is research code written for ROS 1 and Python 2 on a TIAGo robot.
- Run in this environment: only the MuJoCo example (`mujoco_example/run.py`,
  Python 3.11, macOS, no ROS). The ROS package was not built or run here; the
  description of the original system above is taken from its source files.
- The MuJoCo example re-implements the DMP learning and planning of the
  external `dmp` package in `mujoco_example/dmp.py`. The learned forcing terms
  are checked against the ones stored in `dmp_package/movement_new.bag.yaml`.
  Its own limits are listed in
  [mujoco_example/README.md](mujoco_example/README.md).
- Bag and YAML file names are hard-coded in the scripts and are resolved
  relative to the working directory (for example `movement_new.bag` in
  `dmp_main.py`, `movement.bag` in `dmp_yaml_creator.py`, `test.bag` in
  `dmp_alltest.py`, `serving_hey.bag` in `dmp_training.py`). Edit them or run
  the scripts from the directory that contains the bag.
- `package.xml` declares only `roscpp`, `rospy`, `std_msgs` and message
  generation; the other dependencies listed above have to be installed
  separately.
- The scripts are stored without the executable bit, which `rosrun` requires
  (`chmod +x`), and the `install` rules in `CMakeLists.txt` name some scripts
  under `scripts/` that are located in `scripts/functions/`.
- `hackaton_arm`, `rl_serving` and `tiago_task_manager` are not included, so
  the steps that use them need those packages from elsewhere.

## License

No license is specified: there is no `LICENSE` file, and `package.xml`
contains `<license>TODO</license>`.

## Author

[Mohammed Diab](https://github.com/MohammedDiab1)
