# AI for physics

Four small, complete experiments in scientific machine learning. Each one asks the same two questions: how accurate is the learned model against an exact or high-accuracy reference, and does it beat the classical method for the same job? Sometimes the honest answer is no, and that is reported too.

Everything runs on a laptop CPU, uses fixed seeds, and writes its numbers to [`results/`](results). The figures and the table below are drawn from those files.

| Experiment | Result | Against the classical method |
| --- | --- | --- |
| [1. Physics-informed network](#1-physics-informed-network-for-the-burgers-equation) | 0.16 % error, no training data | The finite-volume solver is more accurate and about 11,000 times faster |
| [2. Hamiltonian network](#2-hamiltonian-network) | 59× less energy error than a plain network | Learned from noisy data, with no equation given |
| [3. Neural operator](#3-fourier-neural-operator) | 0.9 % error on new problems, on grids it never saw | In one dimension the spectral solver is still faster and more accurate |
| [4. Differentiable simulator](#4-swing-up-through-a-differentiable-simulator) | Pole upright within 0.28° in 2.5 s | Plan confirmed by an independent integrator |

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

## Run it

```bash
pip install -r requirements.txt pytest
python -m pytest -q                 # physics checks, under a minute
python cartpole_swingup.py          # seconds
python neural_operator.py           # a few minutes
python hamiltonian_net.py           # a few minutes
python burgers_pinn.py              # about half an hour on one core
```

Add `--quick` for a short smoke run that writes nothing. Continuous integration runs the checks and the quick version of all four. Timings depend on the machine; errors should agree closely but not digit for digit across library versions.

## Limits

All data are simulated. The problems are one-dimensional or low-dimensional and were chosen because the right answer is known. Network sizes and training settings were picked by hand, not tuned, for both the proposed models and the baselines. The cart-pole model has no friction, motor dynamics or sensor noise, and nothing here has run on hardware.

## References

- M. Raissi, P. Perdikaris, G. E. Karniadakis, "Physics-informed neural networks", *Journal of Computational Physics* 378, 2019.
- S. Greydanus, M. Dzamba, J. Yosinski, "Hamiltonian neural networks", *NeurIPS*, 2019.
- Z. Li et al., "Fourier neural operator for parametric partial differential equations", *ICLR*, 2021.
- J. D. Cole, "On a quasi-linear parabolic equation occurring in aerodynamics", *Quarterly of Applied Mathematics* 9, 1951.
- E. Hopf, "The partial differential equation $u_t + u u_x = \mu u_{xx}$", *Communications on Pure and Applied Mathematics* 3, 1950.
