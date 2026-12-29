<a href="profile/banner.py"><img src="profile/banner.svg" width="100%" alt="Arash Javadifar, Robotics and Physical AI. A simulated humanoid walks to the right; a plan view below shows its footprints, zero moment points and centre-of-mass path."></a>

I build the software between a sensor and an action: perception, state estimation, simulation and control. I care most about work that can be checked: the projects featured below come with tests, continuous integration and errors measured against a known answer.

**[LinkedIn](https://www.linkedin.com/in/arash-javadifar-abba67320)** &nbsp;&nbsp; **[AI for physics](ai-for-physics)** &nbsp;&nbsp; **[All repositories](https://github.com/jiscop85?tab=repositories)**

## Robotics and perception

<a href="https://github.com/jiscop85/mobile-manipulation"><img src="https://raw.githubusercontent.com/jiscop85/mobile-manipulation/main/docs/demo.webp" width="100%" alt="A mobile robot explores a simulated home with four rooms, finds a red mug, picks it up and puts it next to a teapot. On the right: its camera picture with labels, and the map it draws."></a>

### [Mobile manipulation in unknown homes](https://github.com/jiscop85/mobile-manipulation)

A mobile robot gets one sentence, such as "Put the red mug next to the teapot", in a home it has never seen. It explores, builds a map, finds both objects, plans a grasp and delivers. It completes 29 of 40 missions in homes that were not used for development, with a median position error of 1 cm. Without scan matching it completes none. Simulation only. C++17 core for mapping, planning and grasping, Python, MuJoCo.

<a href="https://github.com/jiscop85/ResilientBot-Core"><img src="https://raw.githubusercontent.com/jiscop85/ResilientBot-Core/main/media/demo.webp" width="100%" alt="A joint, an inverted pendulum and a standing biped, each with a fault. Left the conventional controller, right the one with diagnosis and recovery, below the signals and the state of the supervisor."></a>

### [ResilientBot-Core: robots that keep working with a fault](https://github.com/jiscop85/ResilientBot-Core)

A joint, an inverted pendulum and a standing biped get broken sensors, weak motors, late messages and pushes. Diagnosis and recovery complete significantly more missions than the same controller with the usual sensor checks in 8 of 57 scenarios, and in none significantly fewer. When the tilt sensor of the biped gets an offset, 40 of 40 trials succeed instead of 6. 6840 held-out trials, simulation only. Rust, C++20, Python, MuJoCo.

<a href="https://github.com/jiscop85/ros2-pick-and-place"><img src="https://raw.githubusercontent.com/jiscop85/ros2-pick-and-place/main/docs/run.webp" width="100%" alt="Animation: a six-axis arm carries three parts over a wall, with the picture of its camera in a corner. Every part is lost once on the way, and the arm picks it up again."></a>

### [ROS 2 pick and place that recovers from its own failures](https://github.com/jiscop85/ros2-pick-and-place)

A six-axis arm finds three parts with a colour and depth camera, 0.4 mm median error, and brings them over a wall while parts slip and motions are aborted. With every kind of fault at 10 %, a fixed script completes 5.6 % of the runs and the behaviour tree 94.6 %. Measured in 28,500 simulated runs without a collision. C++17, ROS 2 Jazzy, tested in CI as a complete system.

<a href="https://github.com/jiscop85/sim-to-real-digital-twin"><img src="https://raw.githubusercontent.com/jiscop85/sim-to-real-digital-twin/main/docs/demo.webp" width="100%" alt="Left: a recorded servo swings a pendulum, its digital twin follows and finds the payload. Right: a four-legged robot walks in simulation."></a>

### [Sim-to-real and digital twin](https://github.com/jiscop85/sim-to-real-digital-twin)

A digital twin of a real servo predicts 137 held-out recordings to 11 to 14 mrad, against 26 to 30 for a spring and damper, and finds the mass on the arm to 6.7 g without a force sensor. A walking controller trained with it keeps the right speed in 55 % of the runs in unseen simulated worlds, against 21 to 29 % without the twin or without variation. The recordings are real, the walking robot is simulated. C++17, MuJoCo.

<a href="https://github.com/jiscop85/depthmind"><img src="https://raw.githubusercontent.com/jiscop85/depthmind/main/docs/demo.webp" width="100%" alt="Two photos of a motorcycle become a depth map and then a 3D scene that turns."></a>

### [depthmind: measure in 3D with a webcam or phone](https://github.com/jiscop85/depthmind)

Two or more ordinary photos become a depth map in metres, and every measurement states its own error. On a real reference scene, half of the measured pixels are within 0.3 %. Runs in the browser, with guided calibration and a phone connected by QR code. Tested in CI on Windows and Linux.

<a href="https://github.com/jiscop85/3D-Object-Pose-Estimation/tree/main/benchmark"><img src="https://raw.githubusercontent.com/jiscop85/3D-Object-Pose-Estimation/main/benchmark/figures/examples.jpg" width="100%" alt="Four generated scenes with machine parts, and below them the outlines of the poses found by the best method. In the third scene one outline is wrong: a part that is not in the set was taken for a flange."></a>

### [Benchmark for detection, segmentation and 6D pose](https://github.com/jiscop85/3D-Object-Pose-Estimation/tree/main/benchmark)

Five methods on 300 test scenes, with metrics checked against the BOP and COCO reference code. The best one renders the pose its network found, compares it with the depth image and searches again where they disagree: average recall 0.914, against 0.885 for the strongest classical method, in less than half the time. PyTorch, C++17, OpenCV and ONNX Runtime. CI fails when a score drops. All images are synthetic.

<table>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/jiscop85/3D-Object-Pose-Estimation"><img src="profile/pose.svg" width="100%" alt="Three markers seen at different angles with the estimated 3D cube drawn on each. 500 of 500 test views detected, median error 0.76 degrees and 6.3 mm."></a>
<h3><a href="https://github.com/jiscop85/3D-Object-Pose-Estimation">Object pose from markers</a></h3>
<p>Finds the full position and orientation of an object from a single camera image, using ArUco markers and perspective-n-point. A human-pose module, a FastAPI backend and a React interface sit around it.</p>
<p><sub>Python, OpenCV, FastAPI, React. Measured on 500 synthetic views, 0.3 to 1.0 m away, tilted up to 60°, 50 mm marker.</sub></p>
</td>
<td width="50%" valign="top">
<a href="https://github.com/jiscop85/Intelligent-Drone-Telemetry-System-v2"><img src="profile/telemetry.svg" width="100%" alt="Battery, temperature, speed and wind over one simulated flight with detected faults marked in orange. 640 of 640 injected faults caught, 2.8 percent false alarms, 0.3 percent after the take-off climb."></a>
<h3><a href="https://github.com/jiscop85/Intelligent-Drone-Telemetry-System-v2">Intelligent Drone Telemetry</a></h3>
<p>Streams flight data over MQTT to a live dashboard and a ROS 2 bridge, and flags faults with an isolation forest plus a learned operating envelope. A flight simulator drives the whole system without a drone.</p>
<p><sub>Python, MQTT, ROS 2, PyQt6, scikit-learn. Measured on 10 unseen simulated flights, 30,000 samples. Most false alarms fall in the take-off climb.</sub></p>
</td>
</tr>
</table>

## AI for physics

Learned models of physical systems, each compared with an exact solution and with the classical method for the same job. All six live in [`ai-for-physics`](ai-for-physics), run on a laptop CPU, and report where the classical method still wins.

<table>
<tr>
<td width="50%" valign="top">
<a href="ai-for-physics/README.md#6-friction-of-a-real-servo-motor"><img src="ai-for-physics/figures/friction.svg" width="100%" alt="Measured angle of a pendulum on a servo motor for the same command at 38 and 52 degrees. Position error 14.4 milliradians for the best published model, 10.9 for the learned one."></a>
</td>
<td width="50%" valign="top">
<h3><a href="ai-for-physics/README.md#6-friction-of-a-real-servo-motor">Friction of a real servo motor</a></h3>
<p>489 recordings of real hardware, compared with published friction models. Knowing the motor temperature lowers the best position error by 14 %, and a small network inside the friction law makes it 24 %. A network without the friction law does worse than those models.</p>
</td>
</tr>
</table>

<a href="ai-for-physics/README.md#5-turbulent-flow-with-a-learned-correction"><img src="ai-for-physics/figures/flow.webp" width="100%" alt="Animation of a turbulent flow: the true flow, the coarse solver, which breaks up into noise, and the coarse solver with a network, which follows the true flow longer."></a>

### [Turbulent flow with a learned correction](ai-for-physics/README.md#5-turbulent-flow-with-a-learned-correction)

A small network, trained through the solver, repairs what a coarse grid cannot see. The forecast holds 27 % longer and matches a standard second-order code on a grid 2.6 times finer. Against a well-chosen spectral solver at equal computing time it still loses, and the project shows exactly by how much.

<table>
<tr>
<td width="50%" valign="top">
<a href="ai-for-physics/README.md#4-swing-up-through-a-differentiable-simulator"><img src="ai-for-physics/figures/cartpole.svg" width="100%" alt="Animation: a cart swings a hanging pole upright in 2.5 seconds, balances it and recovers from a push."></a>
<h3><a href="ai-for-physics/README.md#4-swing-up-through-a-differentiable-simulator">Differentiable simulator</a></h3>
<p>Gradients flow through the simulator into every motor command, which gives a swing-up plan and the controller that then balances the pole. An independent integrator confirms the plan.</p>
</td>
<td width="50%" valign="top">
<a href="ai-for-physics/README.md#2-hamiltonian-network"><img src="ai-for-physics/figures/hamiltonian.svg" width="100%" alt="Phase portrait of a pendulum: the plain network spirals away from the true orbit, the Hamiltonian network stays on it."></a>
<h3><a href="ai-for-physics/README.md#2-hamiltonian-network">Hamiltonian network</a></h3>
<p>Learns an energy function from noisy data instead of the motion itself, so energy cannot leak. A plain network of equal size drifts, even though its one-step error is slightly lower.</p>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="ai-for-physics/README.md#1-physics-informed-network-for-the-burgers-equation"><img src="ai-for-physics/figures/burgers.svg" width="100%" alt="Exact solution of the Burgers equation over time, and the network solution on top of the exact profile at time 0.99."></a>
<h3><a href="ai-for-physics/README.md#1-physics-informed-network-for-the-burgers-equation">Physics-informed network</a></h3>
<p>Solves the Burgers equation from the equation alone, then recovers an unknown viscosity from noisy measurements. The classical solver remains more accurate and far faster.</p>
</td>
<td width="50%" valign="top">
<a href="ai-for-physics/README.md#3-fourier-neural-operator"><img src="ai-for-physics/figures/operator.svg" width="100%" alt="An unseen starting profile, the exact solution at time 1, and the network answer on top of it."></a>
<h3><a href="ai-for-physics/README.md#3-fourier-neural-operator">Neural operator</a></h3>
<p>Learns the map from any starting profile to its solution, and keeps its accuracy on grids eight times finer than it was trained on, where a convolutional network fails.</p>
</td>
</tr>
</table>

### More work

| Project | What it does |
| --- | --- |
| [Agri-AI GEE Pro](https://github.com/jiscop85/Agri-AI-GEE-Pro) | Outlines farm fields in multi-season Sentinel-2 imagery with a residual attention U-Net, scored by IoU, Dice and boundary F1 |
| [Satellite Intelligence](https://github.com/jiscop85/satellite_project_complete) | Land-cover classification and change detection, runnable end to end on synthetic satellite scenes |
| [Fire & Smoke Detection](https://github.com/jiscop85/smoke-and-fire-detection) | YOLOv8 and Flask prototype that watches a webcam feed; not a certified safety system |
| [OrbitalForge AI](https://github.com/jiscop85/orbitalforge-ai) | Experimental orchestration of research software, with quality gates before anything is accepted |

## Roadmap: from one joint to a humanoid

A stage counts as finished only when it has produced its evidence. All robot work is simulation for now; none of it is a claim about hardware.

| | Stage | Engineering work | Evidence it must produce | Status |
| :-: | --- | --- | --- | --- |
| 1 | **Smart joint** | Motor model, torque control, feedback | Tracking error, latency, limits | In development |
| 2 | **Robotic leg** | Forward and inverse kinematics, contact | Workspace and stability tests | In development |
| 3 | **Humanoid** | Gait simulation, balance, whole-body control | Reproducible gait and fall metrics | Standing under faults and pushes [measured](https://github.com/jiscop85/ResilientBot-Core) in simulation, walking in development |
| 4 | **Physical AI** | Perception, policy learning, planning | Held-out scenarios and ablations | Perception [measured](https://github.com/jiscop85/3D-Object-Pose-Estimation/tree/main/benchmark) on synthetic scenes, [mobile manipulation](https://github.com/jiscop85/mobile-manipulation) tested in 40 new simulated homes |
| 5 | **Sim-to-real** | System identification, robustness, safety | Bench tests and documented failure modes | [Motor twin](https://github.com/jiscop85/sim-to-real-digital-twin) checked on real recordings, robot only in simulation |

**AI for physics** runs alongside. Physics-informed networks, an inverse problem, a neural operator, differentiable simulation, two-dimensional turbulence and learned friction of a real servo motor are [done](ai-for-physics). The friction model is now part of a [digital twin](https://github.com/jiscop85/sim-to-real-digital-twin), where better prediction also gave better walking in simulation.

## Tools

- **Languages:** Python, C++, TypeScript, JavaScript
- **Learning and vision:** PyTorch, TensorFlow, JAX, scikit-learn, OpenCV, Hugging Face, Ollama
- **Robotics and scientific computing:** ROS 2, MQTT, MAVSDK, NumPy, SciPy, pandas, Jupyter, Google Earth Engine
- **Services and data:** FastAPI, Flask, Django, React, Node.js, PostgreSQL, MongoDB, Redis
- **Delivery:** Docker, Kubernetes, Git, Linux, GitHub Actions

<details>
<summary><b>The banner is a simulation</b></summary>
<br>

The robot follows an exact periodic solution of the linear inverted pendulum, the model behind many walking robots. With the centre of mass at height $z$ and the zero moment point at $p$,

```math
\ddot{c} = \frac{g}{z}\,(c - p)
```

and for step length $S$, step time $T$, half stance width $D$ and $\omega = \sqrt{g/z}$, the motion that repeats every step is

```math
x(t) = \frac{S}{2}\,\frac{\sinh \omega (t - T/2)}{\sinh (\omega T/2)}, \qquad y(t) = D\,\frac{\cosh \omega (t - T/2)}{\cosh (\omega T/2)}
```

Inverse kinematics turns that path into hip, knee and ankle angles, which become the animation. The diamond is the capture point $c + \dot{c}/\omega$: where the robot would have to put its foot to stop.

The animation runs at half speed. Source: [`banner.py`](profile/banner.py). The project figures are drawn from measured results by the scripts in [`profile`](profile), and can be regenerated.

</details>

## Working together

I am interested in open-source robotics, computer vision, autonomous systems and scientific machine learning. The most useful contributions to these projects are reproducible issues, benchmarks and tests. [LinkedIn](https://www.linkedin.com/in/arash-javadifar-abba67320) is the best place to reach me.
