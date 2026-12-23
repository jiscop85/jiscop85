"""Differentiable physics: swing a pole upright by sending gradients through the simulator, then balance it.

The simulator is ordinary RK4 code. Automatic differentiation gives (1) the gradient of the final state with respect
to every motor command, used to plan the swing-up, and (2) the linearisation at the top, used for LQR balancing.
The plan is checked by replaying it in an independent high-accuracy integrator (SciPy DOP853).

Cart 1.0 kg, pole mass 0.3 kg at 0.5 m on a massless rod, force limit 10 N, track +-1.2 m.

    python cartpole_swingup.py [--quick]
"""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.linalg import solve_discrete_are  # noqa: E402

from aiphys.report import args, save, timed  # noqa: E402

M, m, L, G = 1.0, 0.3, 0.5, 9.81
F_MAX, TRACK, DT, N = 10.0, 1.2, 0.02, 125                 # 125 steps of 20 ms = 2.5 s
UP = jnp.array([0.0, jnp.pi, 0.0, 0.0])


def dynamics(s, force, lib=jnp):
    """State (cart x, pole angle th from hanging down, and their rates)."""
    _, th, v, w = s
    sn, cs = lib.sin(th), lib.cos(th)
    acc = (force + m * sn * (L * w ** 2 + G * cs)) / (M + m * sn ** 2)
    return lib.stack([v, w, acc, -(acc * cs + G * sn) / L])


def energy(s, lib=jnp):
    _, th, v, w = s
    return 0.5 * (M + m) * v ** 2 + m * L * v * w * lib.cos(th) + 0.5 * m * (L * w) ** 2 - m * G * L * lib.cos(th)


def step(s, force, dt=DT, sub=2):
    h = dt / sub
    for _ in range(sub):
        k1 = dynamics(s, force)
        k2 = dynamics(s + h / 2 * k1, force)
        k3 = dynamics(s + h / 2 * k2, force)
        k4 = dynamics(s + h * k3, force)
        s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return s


def simulate(forces, s0):
    def f(s, u):
        n = step(s, u)
        return n, n
    return jnp.concatenate([s0[None], jax.lax.scan(f, s0, forces)[1]])


def cost(raw):
    forces = F_MAX * jnp.tanh(raw)
    path = simulate(forces, jnp.zeros(4))
    err = path[-1] - UP
    off_track = jnp.maximum(jnp.abs(path[:, 0]) - 0.9 * TRACK, 0)
    smooth = jnp.sum(jnp.diff(forces, prepend=0.0) ** 2)
    effort = jnp.sum(forces ** 2) * DT
    return 50 * jnp.sum(err ** 2) + 100 * jnp.sum(off_track ** 2) + 1e-2 * effort + 1e-4 * smooth


def plan(iters, seed=0):
    opt = optax.chain(optax.clip_by_global_norm(5.0), optax.adam(optax.cosine_decay_schedule(0.03, iters, 0.02)))
    raw = 0.01 * jax.random.normal(jax.random.PRNGKey(seed), (N,))

    def it(c, _):
        r, s = c
        val, g = jax.value_and_grad(cost)(r)
        up, s = opt.update(g, s)
        return (optax.apply_updates(r, up), s), val
    (raw, _), hist = jax.jit(lambda c: jax.lax.scan(it, c, None, length=iters))((raw, opt.init(raw)))
    return F_MAX * jnp.tanh(raw), hist


def replay(forces, s0=np.zeros(4)):
    """Same commands, zero-order hold, integrated at 1e-11 tolerance by code that shares no solver with the planner."""
    s, out = np.array(s0), [np.array(s0)]
    for u in np.asarray(forces):
        s = solve_ivp(lambda t, y: dynamics(y, u, np), (0, DT), s, method="DOP853", rtol=1e-11, atol=1e-12).y[:, -1]
        out.append(s)
    return np.array(out)


def lqr():
    A, B = jax.jacfwd(step, (0, 1))(UP, 0.0)
    A, B = np.array(A), np.array(B)[:, None]
    P = solve_discrete_are(A, B, np.diag([10.0, 10, 1, 1]), np.array([[0.1]]))
    return np.linalg.solve(0.1 + B.T @ P @ B, B.T @ P @ A)[0], A, B


def balance(s, k, steps, kick_at=50, kick=0.6):
    """Hold the pole up; a sideways push changes the pole rate by ``kick`` rad/s one second in."""
    out, us = [np.array(s)], []
    for i in range(steps):
        if i == kick_at:
            s = s + np.array([0, 0, 0, kick])
        u = float(np.clip(-k @ (s - np.asarray(UP)), -F_MAX, F_MAX))
        s = np.asarray(step(jnp.array(s), u))
        out.append(s)
        us.append(u)
    return np.array(out), np.array(us)


if __name__ == "__main__":
    a = args()
    (forces, hist), sec = timed(lambda: plan(200 if a.quick else 4000))
    path = np.asarray(simulate(forces, jnp.zeros(4)))
    check = replay(forces)
    g = np.asarray(jax.grad(cost)(0.1 * jnp.ones(N)))
    eps, d = 1e-6, np.random.default_rng(0).normal(size=N)
    fd = (cost(0.1 + eps * jnp.array(d)) - cost(0.1 - eps * jnp.array(d))) / (2 * eps)
    f = np.asarray(forces)
    work = float(np.sum(f * np.diff(check[:, 0])))
    k, A, B = lqr()
    step = jax.jit(step)
    held, us = balance(path[-1], k, 30 if a.quick else 200)
    out = {"iterations": len(hist), "seconds": sec, "dt": DT, "force_limit_N": F_MAX,
           "final_angle_error_deg": float(np.degrees(abs(check[-1, 1] - np.pi))),
           "final_rates": check[-1, 2:].tolist(), "peak_force_N": float(np.abs(f).max()),
           "track_used_m": float(np.abs(check[:, 0]).max()),
           "planner_vs_dop853_max_state_error": float(np.abs(path - check).max()),
           "energy_balance_error_J": abs(work - float(energy(check[-1], np) - energy(check[0], np))),
           "gradient_vs_finite_difference_rel": float(abs(g @ d - fd) / abs(fd)),
           "open_loop_unstable_poles": float(np.abs(np.linalg.eigvals(A)).max()),
           "closed_loop_spectral_radius": float(np.abs(np.linalg.eigvals(A - B @ k[None])).max()),
           "balance_final_angle_deg": float(np.degrees(abs(held[-1, 1] - np.pi))),
           "balance_peak_angle_deg": float(np.degrees(np.abs(held[:, 1] - np.pi).max()))}
    print(out)
    full = np.concatenate([check, held[1:]])
    out["path"] = full[:, :2].round(4).tolist()
    out["force"] = np.concatenate([f, us]).round(3).tolist()
    save("cartpole_swingup", out, a)
