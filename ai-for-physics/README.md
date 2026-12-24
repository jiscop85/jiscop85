# AI for physics

Six complete experiments in scientific machine learning. Each one asks the same two questions: how accurate is the learned model against an exact or high-accuracy reference, and does it beat the classical method for the same job? Sometimes the honest answer is no, and that is reported too.

Everything runs on a laptop CPU, uses fixed seeds, and writes its numbers to [`results/`](results). The figures and the table below are drawn from those files.

| Experiment | Result | Against the classical method |
| --- | --- | --- |
| [1. Physics-informed network](#1-physics-informed-network-for-the-burgers-equation) | 0.16 % error, no training data | The finite-volume solver is more accurate and about 11,000 times faster |
| [2. Hamiltonian network](#2-hamiltonian-network) | 59× less energy error than a plain network | Learned from noisy data, with no equation given |
| [3. Neural operator](#3-fourier-neural-operator) | 0.9 % error on new problems, on grids it never saw | In one dimension the spectral solver is still faster and more accurate |
| [4. Differentiable simulator](#4-swing-up-through-a-differentiable-simulator) | Pole upright within 0.28° in 2.5 s | Plan confirmed by an independent integrator |
| [5. Turbulent flow with a learned correction](#5-turbulent-flow-with-a-learned-correction) | Forecast holds 27 % longer on the same grid | Matches a second-order code on a 2.6 times finer grid, but a finer spectral grid is still cheaper |
| [6. Friction of a real servo motor](#6-friction-of-a-real-servo-motor) | Position error 24 % lower than the best published model, on real recordings | More than half of the gain comes from knowing the temperature, the rest from learning |

## 1. Physics-informed network for the Burgers equation

<img src="figures/burgers.svg" width="640" alt="Exact solution over time with a steep front, and the network's solution at time 0.99 on top of the exact one.">

$u_t + u\,u_x = \nu\,u_{xx}$ on $[-1, 1]$ with $u(x,0) = -\sin \pi x$, zero at both ends and $\nu = 0.01/\pi$. A steep front forms at the centre, which is what makes the problem hard.

**Forward.** The network ($3,297$ weights) is never shown a solution. Initial and boundary values are built into its form, and training only reduces the residual of the equation at 6,000 points. The reference is the exact Cole–Hopf solution.

| | Relative $L^2$ error | Largest error | Time on one CPU core |
| --- | --- | --- | --- |
| Physics-informed network | 0.16 % | 0.011 | 404 s |
| Finite volume, 1,024 cells | 0.05 % | 0.005 | 0.04 s |

**Inverse.** Now $\nu$ is unknown and has to be recovered from 1,000 noisy measurements. The classical route fits the finite-volume solver to the same data. The last column follows from the Cramér–Rao bound: the median error of the best possible unbiased method.

| Noise | Network | Solver fit | Best possible |
| --- | --- | --- | --- |
| 0.01 | 3.1 % | 0.3 % | 0.6 % |
| 0.05 | 5.7 % | 0.8 % | 3.1 % |

These are medians over only five data sets, so they are rough: the solver fit cannot really beat the bound, it was lucky here. The network's gap at low noise is not luck. All five of its estimates are 2 to 8 % too high, which points to a front it does not resolve sharply enough. For this problem the solver fit is the better tool, and it takes seconds instead of two minutes.

Code: [`burgers_pinn.py`](burgers_pinn.py)

## 2. Hamiltonian network

<img src="figures/hamiltonian.svg" width="640" alt="Phase portrait: the plain network spirals inwards, the Hamiltonian network stays on the true orbit.">

Two networks of equal size learn a pendulum from the same 600 noisy samples. The plain one predicts the motion directly. The Hamiltonian one learns a single energy function $H(q,p)$ and gets the motion from $\dot q = \partial H/\partial p$, $\dot p = -\partial H/\partial q$, so its flow cannot create or lose that energy.

Medians over 10 training runs and 200 unseen starts, followed for 100 time units (about 16 swings):

| | One-step field error | Energy error at the end | Angle error |
| --- | --- | --- | --- |
| Plain network | 0.0086 | 0.251 | 0.94 rad |
| Hamiltonian network | 0.0105 | 0.0043 | 0.14 rad |

The interesting part is the first column: judged one step at a time, the plain network looks slightly *better*. The structure only pays off over a long rollout, and there it decides everything.

Energies are in natural units, where lifting the pendulum to the top costs 2.

Code: [`hamiltonian_net.py`](hamiltonian_net.py)

## 3. Fourier neural operator

<img src="figures/operator.svg" width="640" alt="An unseen starting profile, the exact solution at time 1, and the network's answer on top of it.">

A physics-informed network solves one problem. A neural operator learns the map from *any* starting profile $u(x,0)$ to the solution $u(x,1)$. It is trained on 1,000 solved examples on a 64-point grid and tested on 200 new ones.

| Mean relative error | 64 points (trained) | 128 | 256 | 512 |
| --- | --- | --- | --- | --- |
| Fourier neural operator | 0.88 % | 0.88 % | 0.89 % | 0.89 % |
| Convolutional network, same size | 0.92 % | 115 % | 120 % | 114 % |

On the training grid the two are equal. On finer grids the convolutional network fails completely, because its kernel is tied to the grid spacing, while the operator's error does not move.

Is it faster than solving the equation? Not here. For 200 problems on 128 points the operator takes 29 ms, and the spectral solver takes 22 ms with an error of only 0.01 %. The case for neural operators rests on expensive two- and three-dimensional problems, which this experiment does not test.

Code: [`neural_operator.py`](neural_operator.py)

## 4. Swing-up through a differentiable simulator

<img src="figures/cartpole.svg" width="640" alt="Animation: a cart swings a hanging pole upright, balances it and recovers from a push.">

The simulator of a cart and pole is ordinary code, written so that it can be differentiated. That gives the gradient of the final state with respect to all 125 motor commands, and gradient descent turns it into a swing-up plan. The same derivatives, taken at the top, give the linear model for the LQR controller that balances the pole and absorbs a push.

| Check | Value |
| --- | --- |
| Angle error at the top, in the independent integrator (SciPy DOP853, tolerance 1e-11) | 0.28° |
| Largest state difference between the two integrators | 2e-6 |
| Work done by the motor minus energy gained | 7e-14 J |
| Gradient through the simulator against finite differences, relative | 3e-10 |
| Peak force, limit 10 N | 9.5 N |
| Largest tilt after a push of 0.6 rad/s | 4.2° |

Code: [`cartpole_swingup.py`](cartpole_swingup.py)

## 5. Turbulent flow with a learned correction

<img src="figures/flow.webp" width="100%" alt="Animation of vorticity: the true flow, the coarse solver, which breaks up into noise, and the coarse solver with a network, which follows the true flow longer.">

Two-dimensional turbulence, driven by a steady force and followed on a periodic square ($\nu = 10^{-3}$, forcing $\sin 4y$, linear drag 0.1). A 64 × 64 grid cannot hold the smallest eddies, so the coarse solver slowly fills with noise and loses the flow. A small convolutional network adds a correction every 0.16 time units. It is trained *through* the solver, on 48 flows computed at 256 × 256, and tested on 16 new ones.

The score is the time until the forecast's correlation with the true flow falls below 0.9, compared on the scales that every grid can represent.

| Solver | Forecast holds for | Computing time per time unit |
| --- | --- | --- |
| Spectral, 64² | 4.27 ± 0.18 | 17 ms |
| Spectral, 64², Leith turbulence model | 4.37 ± 0.18 | 23 ms |
| **Spectral, 64², learned correction** | **5.44 ± 0.18** | **45 ms** |
| Spectral, 80² | 5.38 ± 0.28 | 29 ms |
| Spectral, 96² | 5.88 ± 0.24 | 51 ms |
| Spectral, 128² | 8.04 ± 0.16 | 111 ms |

**The network clearly helps, and still loses.** At the same accuracy, the plain spectral solver on a slightly finer grid (82²) needs only 0.7 to 0.8 times the computing time. Two complete runs gave the same forecast times to every digit shown, but speed ratios of 0.69 and 0.78, so read the timings as good to about 15 %. The table shows the first run.

<img src="figures/flow_cost.svg" width="100%" alt="Forecast time against computing time. The learned solvers lie below the line of the classical solver.">

**The verdict depends on the opponent.** The same network matches a second-order grid code at about 168², a grid 2.6 times finer in each direction. Compared only with that, it would look like a large win. Published speed-ups have been criticised for exactly this choice of baseline [McGreivy and Hakim 2024].

**How much could a better network change?** If the correction cost nothing at all, the speed-up would be 1.8. That is the ceiling for this accuracy, so a faster implementation could tip the balance but not by much. In a side test, doubling the width of the network lowered its error over one interval by only 8 %, which suggests that much of what is lost is simply not in the coarse field any more.

The trained networks are in [`results/`](results), so the comparison can be repeated without training. The 32 × 32 case is in the same file and tells the same story.

Code: [`flow_closure.py`](flow_closure.py), solver in [`aiphys/flow2d.py`](aiphys/flow2d.py)

## 6. Friction of a real servo motor

<img src="figures/friction.svg" width="640" alt="Measured angle of a pendulum on a servo motor for the same command at 38 and at 52 degrees. The warm motor lifts it less far, and it swings back further.">

The other experiments use simulated data. This one uses **489 recordings of real hardware**: a pendulum on each of the three outputs of an MD300 servo motor, published by MangDang. Friction in such a gearbox has no exact equation. The BAM project [Duclusaud et al. 2024] describes it with a series of models, M1 to M6, with more and more terms for load, speed and standstill.

Given only the commands, a model has to predict the complete movement of 6 to 7 seconds. The score is the mean position error on the 137 recordings with a controller gain that no model was trained on, the same hold-out that MangDang used.

<img src="figures/friction_methods.svg" width="100%" alt="Position error of seven models in milliradians. Network without friction law 15.7, published M6 15.0, published M3 14.4, learned friction 13.1, M3 with temperature 12.6, M6 with temperature 12.3, learned friction with temperature 10.9.">

**The larger step is not from learning.** The same command, repeated at another motor temperature, gave movements that differ by 17 mrad on average (24 pairs of a lift-and-drop movement). That is more than the error of the published models, which do not know the temperature. Three extra numbers for it bring the best classical error from 14.4 to 12.3 mrad.

**Learning adds to that.** A small network sets the friction limit and a small extra torque with a short memory, and is trained through the simulator. The error falls further, to 10.9 mrad.

| Learned friction with temperature, compared with | Error is lower by | 95 % interval | Better on |
| --- | --- | --- | --- |
| Published M3, the best published model here | 3.5 mrad (24 %) | 1.0 to 6.8 | 69 % of the recordings |
| M3 fitted with temperature | 1.7 mrad | 0.6 to 3.0 | 69 % |
| M6 fitted with temperature, the best classical model | 1.4 mrad | 0.4 to 2.5 | 69 % |

**Physics has to stay in the model.** A network of the same kind without the friction law, which only adds a free torque, is worse than the published models M3 to M6. The friction limit guarantees that friction resists the movement and can hold the joint still.

**What to be careful about**

- Most of the improvement comes from a few difficult recordings. The median error falls much less, from 9.5 to 8.4 mrad.
- On one of the three motor outputs, learning gives nothing beyond temperature (11.3 and 11.4 mrad).
- **For heavier loads than in training, no advantage is proven.** The learned model has an error of 35.8 mrad and M3 with temperature 36.7, on only five such loads. Recordings with these loads had also been used while the network was being designed.
- The resistance that the M6 fit finds grows by 4.3, 1.3 and 3.9 % for every 10 °C on the three outputs. Copper gives 3.6 % from 40 °C. Two of the three fit well, but the data determine only combinations of the motor constants, so this is a hint and not a measurement.
- This is one motor design, recorded by others.

**How the comparison was kept fair.** The simulator was checked against the original BAM code on all 489 recordings: equal errors to three digits, single positions within 1.3 × 10⁻⁴ rad. The network was designed with another gain (80) held out. The intervals treat all recordings with the same load as one group. Two things were corrected after the first test results were known, both in favour of the classical models: their fit had got stuck far from its optimum, so it now starts from the published solution and the best of three fits is used, chosen by training error, while the network's errors are averaged over three; and M3 and M5 were added, because M6 is the best published model on the training recordings only.

Code: [`friction_learning.py`](friction_learning.py), simulator in [`aiphys/actuator.py`](aiphys/actuator.py)

## Run it

```bash
pip install -r requirements.txt pytest
python -m pytest -q                 # physics checks, under a minute
python cartpole_swingup.py          # seconds
python neural_operator.py           # a few minutes
python hamiltonian_net.py           # a few minutes
python burgers_pinn.py              # about half an hour on one core
python flow_closure.py data         # high-resolution flows, about 45 minutes
python flow_closure.py test         # comparison with the saved networks, about 10 minutes
python flow_closure.py train --grid 64      # optional, about 50 minutes
python friction_learning.py check   # downloads the recordings (58 MB) and repeats the comparison, a minute
python friction_learning.py run     # optional: all fits again, more than an hour
```

Add `--quick` to the first four for a short smoke run that writes nothing. Continuous integration runs the checks, including one new flow for the saved network, and those quick versions. Timings depend on the machine; errors should agree closely but not digit for digit across library versions.

## Limits

Only the servo experiment uses real measurements, of a single motor design recorded by others; all other data are simulated. The simulated problems have at most two space dimensions and were chosen because the right answer is known or can be computed. Network sizes and training settings were picked by hand, not tuned, for both the proposed models and the baselines. The cart-pole model has no friction, motor dynamics or sensor noise, and none of the models here has controlled real hardware.

## References

- M. Raissi, P. Perdikaris, G. E. Karniadakis, "Physics-informed neural networks", *Journal of Computational Physics* 378, 2019.
- S. Greydanus, M. Dzamba, J. Yosinski, "Hamiltonian neural networks", *NeurIPS*, 2019.
- Z. Li et al., "Fourier neural operator for parametric partial differential equations", *ICLR*, 2021.
- D. Kochkov et al., "Machine learning–accelerated computational fluid dynamics", *PNAS* 118, 2021.
- G. Dresdner et al., "Learning to correct spectral methods for simulating turbulent flows", *Transactions on Machine Learning Research*, 2023.
- N. McGreivy, A. Hakim, "Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related partial differential equations", *Nature Machine Intelligence* 6, 2024.
- M. Duclusaud et al., "Extended Friction Models for the Physics Simulation of Servo Actuators", [arXiv:2410.08650](https://arxiv.org/abs/2410.08650), 2024. Code and models: [Rhoban/bam](https://github.com/Rhoban/bam), Apache License 2.0. Recordings and fitted parameters: [mangdangroboticsclub/bam](https://github.com/mangdangroboticsclub/bam).
- J. D. Cole, "On a quasi-linear parabolic equation occurring in aerodynamics", *Quarterly of Applied Mathematics* 9, 1951.
- E. Hopf, "The partial differential equation $u_t + u u_x = \mu u_{xx}$", *Communications on Pure and Applied Mathematics* 3, 1950.
