# DynamicMovementPrimitives
Learning From Demonstrations
Imitation:

To train a movement:
Define the type of movement in movements.yaml
File:

hackaton_arm/config/movements.yaml

2. Save the defined trajectory in a rosparam

roslaunch hackaton_arm playmotion_movements.launch

*if you want to check it, you can run: rosparam list /play_motion/motions/
3. In order to execute the trajectory run:

rosrun play_motion run_motion openDraw     (or serving_finished)

4. Train the movement  running:

rosrun dmp_package dmp_training.py

Executing the movement with different position

Launch different service nodes

roslaunch dmp dmp.launch
rosrun dmp_package dmp_service.py (change the rute of .bag file (line 102))
Name of the service: ‘moveArm’

Example of how to use it in:
    
tiago_task_manager/src/tests/tiago_test.cpp

## MuJoCo example

`mujoco_example/` contains a version of the pipeline that runs without ROS.
It reads the demonstration in `dmp_package/movement_new.bag`, learns a DMP
from it and replays it on a simulated PAL TIAGo in MuJoCo, once to the
demonstrated goal and once to a new goal, and checks that the end effector
reaches both.

```
pip install -r mujoco_example/requirements.txt
python mujoco_example/run.py
```

See [mujoco_example/README.md](mujoco_example/README.md) for details and limits.
