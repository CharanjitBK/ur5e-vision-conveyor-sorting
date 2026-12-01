# Vision-guided conveyor sorting with a UR5e in MuJoCo and Gazebo

A UR5e sorts coloured objects from a conveyor belt into four colour bins. The same task, with the same
geometry, camera, belt speed, seeds and motion plan, runs in **MuJoCo 3** and in **Gazebo Classic 11
(ROS 2 Humble)**. An oriented-box **YOLO11n-OBB** detector is trained only on MuJoCo images and is used in
Gazebo without retraining (simulator-to-simulator transfer).

This is the second project of a series. It builds on the workcell, UR5e model and controllers of
[ur5e-mujoco-vs-gazebo](https://github.com/CharanjitBK/ur5e-mujoco-vs-gazebo) (first paper: pick-and-place,
peg-in-hole and tapping). Only the new files are in this repository. See [Setup](#setup).

The write-up is in `paper/paper_cv.tex`. It was written for documentation and has not been submitted anywhere.

## Result

20 seeded runs of 8 objects per condition (160 picks per condition).

| | MuJoCo | Gazebo |
|---|---|---|
| Sorted correctly, oracle poses | 160/160 | 160/160 |
| Sorted correctly, YOLO | 160/160 | 160/160 |
| Lower 95 % bound (YOLO, Wilson) | 97.7 % | 97.7 % |
| Position error, mean / p95 / max (mm) | 0.29 / 0.97 / 1.30 | 0.46 / 1.06 / 2.93 |
| Yaw error, mean / p95 / max (deg) | 1.0 / 2.3 / 6.7 | 1.4 / 2.8 / 23.2 |
| Inference time, mean / p95 (ms) | 35 / 42 | 55 / 81 |

The task does not separate the simulators by success rate. What did differ is described in the paper:
a 30 mm box side equals the minimum finger gap, so the grasp that worked in MuJoCo (soft contacts) failed in
Gazebo (stiff contacts) and the box is now gripped across its 60 mm side in both. The camera and the belt also
had to be modelled differently in each simulator (depth sensor, kinematic belt).

![overhead camera, MuJoCo](docs/mujoco_check_top.png)

## Simulation videos

Recordings of one YOLO run (8 objects) in MuJoCo and in Gazebo are on Google Drive:
[Simulation videos](https://drive.google.com/drive/folders/1bTpao0MAA7bJP5BDAgjvsEYUEeK18oIL?usp=sharing)

## The two modes

- **oracle**: no camera image. Colour, position, height and yaw of the leading object are read from the simulator.
  A reference for what arm, grasp and physics achieve with perfect perception. Not a computer-vision method.
- **yolo**: the pose comes from the rendered RGB-D image through the detector, with the pinhole geometry
  described in the paper. This is the full perception-to-action pipeline.

Both modes share planner, grasps and seeds, so any difference between them is caused by the detector.

## Repository layout

```
common/
  make_conveyor_scene.py     writes the MuJoCo scene (table, belt, 4 bins, 8 objects, overhead camera)
  make_gz_conveyor.py        writes the Gazebo world ur5e_conveyor.world
  conveyor_plan.py           shared IK / straight-line Cartesian planner (both simulators)
  conveyor_sort_mujoco.py    MuJoCo sorter   (args: N_RUNS, yolo|oracle, [WEIGHTS], [view])
  conveyor_sort_gazebo.py    Gazebo sorter   (args: N_RUNS, yolo|oracle, [WEIGHTS])
  yolo_server.py             YOLO inference in a venv subprocess (Gazebo side uses system python)
  gen_yolo_dataset.py        renders the labelled training / validation / test images
  train_yolo.py              trains YOLO11n-OBB
  download_weights.py        downloads the trained best.pt from Google Drive
  gz_conveyor_check.py, gz_yolo_probe.py, gz_conveyor_demo.py, conveyor_demo.py   sanity checks
ur5_experiment/worlds/       ur5e_conveyor.world (generated, kept for convenience)
paper/                       paper_cv.tex, results_table.tex, fig_detection.*, analyze_conveyor.py
results/                     picks.csv of all four conditions + summary.json
docs/                        images
```

## Setup

1. Clone the first repository to `/root/ur5_project` (the scripts assume this path, as in the first project)
   and follow its README for ROS 2 Humble, the UR packages, the Docker container and the `venv`.
2. Clone this repository next to it and copy the new files in:
   ```bash
   git clone https://github.com/CharanjitBK/ur5e-conveyor-sorting-yolo.git
   cd ur5e-conveyor-sorting-yolo
   cp common/* /root/ur5_project/common/
   cp ur5_experiment/worlds/ur5e_conveyor.world /root/ur5_project/ur5_comparison_ws/src/ur5_experiment/worlds/
   ```
3. Extra Python packages in the analysis venv: `venv/bin/pip install ultralytics pillow`
   (pulls in PyTorch). The detector runs on the CPU.

## Reproduce

All commands run from `/root/ur5_project`. Terminal labels: **container** = the `ros-humble` Docker container.

**1. Scene and dataset (container, venv)**
```bash
venv/bin/python common/make_conveyor_scene.py
MUJOCO_GL=egl venv/bin/python common/gen_yolo_dataset.py 400 100 data/yolo 100
venv/bin/python common/train_yolo.py 50          # -> data/yolo_runs/obb_n/weights/best.pt
```

**2. MuJoCo runs (container, venv)**
```bash
MUJOCO_GL=egl venv/bin/python common/conveyor_sort_mujoco.py 20 oracle
MUJOCO_GL=egl venv/bin/python common/conveyor_sort_mujoco.py 20 yolo
MUJOCO_GL=egl venv/bin/python common/conveyor_sort_mujoco.py 1 yolo view    # live viewer
```

**3. Gazebo runs (container).** Terminal 1: launch Gazebo with the conveyor world.
```bash
pkill -9 gzserver; pkill -9 gzclient
source /opt/ros/humble/setup.bash
source /root/ur5_project/ur5_comparison_ws/install/setup.bash
ros2 launch ur_simulation_gazebo ur_sim_control.launch.py \
  ur_type:=ur5e launch_rviz:=false \
  runtime_config_package:=ur5_experiment \
  controllers_file:=ur5e_gripper_controllers.yaml \
  description_package:=ur5_experiment \
  description_file:=ur5e_gripper.urdf.xacro \
  world:=/root/ur5_project/ur5_comparison_ws/src/ur5_experiment/worlds/ur5e_conveyor.world
```
Terminal 2, after every relaunch:
```bash
source /opt/ros/humble/setup.bash
source /root/ur5_project/ur5_comparison_ws/install/setup.bash
ros2 run controller_manager spawner finger_effort_controller -c /controller_manager
ros2 run controller_manager spawner forward_velocity_controller -c /controller_manager --inactive
ros2 service call /controller_manager/switch_controller controller_manager_msgs/srv/SwitchController \
  "{activate_controllers: ['forward_velocity_controller'], deactivate_controllers: ['joint_trajectory_controller'], strictness: 1}"
python3 common/conveyor_sort_gazebo.py 20 oracle
python3 common/conveyor_sort_gazebo.py 20 yolo
```
Do not press Ctrl+Z in the launch terminal: a suspended `gzserver` blocks the next launch (kill it first).
Gazebo is kept at real time, so a 20-run condition takes a long time.

**4. Analysis (venv).** Run from this repository; it reads the `picks.csv` files in `results/`
(or your own runs, copied to the same folder layout).
```bash
venv/bin/python paper/analyze_conveyor.py results paper
```
This writes `results_table.tex`, `fig_detection.pdf/png` and `summary.json` (needs `pandas`, `scipy`, `matplotlib`).

**5. Paper.** `cd paper && pdflatex paper_cv.tex` (twice). Needs the IEEEtran class.

## Notes and limitations

- Everything is simulated. The detector sees clean renders with light brightness jitter and pixel noise;
  transfer to a real camera is not tested.
- Gazebo needs a ROS 2 CLI workaround on some setups: `ros2 control` commands can hang on the daemon, so
  service calls are used above instead.
- The velocity controller (Gazebo) and the position actuators (MuJoCo) differ, as in the first project.
- Paths are hard-coded to `/root/ur5_project` at the top of each script.

## Weights

The trained detector (`best.pt`, about 6 MB) is not stored in this repository. Download it from
[Google Drive](https://drive.google.com/file/d/1qWcKJTLxPrSG5xkQxeBESMMyv-OzEjky/view?usp=sharing) or run, from `/root/ur5_project`:
```bash
python3 common/download_weights.py       # -> data/yolo_runs/obb_n/weights/best.pt
```
That is the default path the sorter scripts read. To use another file, pass it as the third argument of the
sorter scripts. You can also train your own (step 1 of Reproduce).

## Licences

Code and paper: MIT (see `LICENSE`). The detector is built with
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0. Trained
weights derived from it are covered by that licence. The UR5e model comes from MuJoCo Menagerie and the UR
ROS 2 packages (see the first repository).

## Citation

C. Bangalore Kumar, "Vision-Guided Conveyor Sorting with a UR5e in MuJoCo and Gazebo: A Simulator-to-Simulator
Transfer Study," unpublished project report, Technische Hochschule Deggendorf, 2026.
