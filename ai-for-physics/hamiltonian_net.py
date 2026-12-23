"""Hamiltonian neural network: build energy conservation into the model instead of hoping it is learned.

Two networks of equal size see the same noisy samples of a pendulum's motion. The plain one predicts the vector
field (dq/dt, dp/dt) directly. The Hamiltonian one learns a scalar H(q, p) and derives the motion from Hamilton's
equations, so its flow conserves H by construction. Both are then rolled out about 16 periods from unseen states.

Pendulum in natural units: H = p^2 / 2 + 1 - cos q, period 2 pi for small swings.

    python hamiltonian_net.py [--quick]
"""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from aiphys.nets import adam, count, init_mlp, mlp  # noqa: E402
from aiphys.report import args, save  # noqa: E402

NOISE = 0.05


def energy(s):
    return 0.5 * s[..., 1] ** 2 + 1 - jnp.cos(s[..., 0])


def true_field(s):
    return jnp.stack([s[..., 1], -jnp.sin(s[..., 0])], -1)


def plain_field(params, s):
    return mlp(params, s)


def hamiltonian_field(params, s):
    dh = jax.grad(lambda z: mlp(params, z)[0])(s)
    return jnp.stack([dh[1], -dh[0]])


def rollout(field, s0, t_end, dt=0.02, keep=5):
    """RK4; at this step size its own energy error is far below the learned models' errors."""
    def step(s, _):
        k1 = field(s)
        k2 = field(s + dt / 2 * k1)
        k3 = field(s + dt / 2 * k2)
        k4 = field(s + dt * k3)
        return s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), s
    _, path = jax.lax.scan(step, s0, None, length=int(round(t_end / dt)) + 1)
    return path[::keep]


def states(key, n, e_lo, e_hi):
    """Random swinging states with energy in [e_lo, e_hi] (below 2 the pendulum does not go over the top)."""
    a, b = jax.random.split(key)
    e = jax.random.uniform(a, (n,), minval=e_lo, maxval=e_hi)
    phase = jax.random.uniform(b, (n,), maxval=2 * jnp.pi)
    q = jnp.arccos(1 - e) * jnp.cos(phase)
    return jnp.stack([q, jnp.sign(jnp.sin(phase)) * jnp.sqrt(2 * jnp.maximum(e - 1 + jnp.cos(q), 0))], -1)


def experiment(seed, steps, n_train=600, n_test=20, t_end=100.0):
    k = jax.random.split(jax.random.PRNGKey(seed), 5)
    s = states(k[0], n_train, 0.02, 1.7)
    target = true_field(s) + NOISE * jax.random.normal(k[1], s.shape)
    s0 = states(k[2], n_test, 0.2, 1.5)
    truth = jax.vmap(lambda z: rollout(true_field, z, t_end))(s0)
    out = {}
    models = (("plain", plain_field, (2, 64, 64, 2)), ("hamiltonian", hamiltonian_field, (2, 64, 64, 1)))
    for name, field, sizes in models:
        params = init_mlp(k[3], sizes)

        def loss(p, _):
            return jnp.mean((jax.vmap(field, (None, 0))(p, s) - target) ** 2)
        params, hist = adam(loss, params, steps, 5e-3)
        path = jax.jit(jax.vmap(lambda z: rollout(lambda y: field(params, y), z, t_end)))(s0)
        grid = states(k[4], 2000, 0.02, 1.7)
        test = jnp.sqrt(jnp.mean((jax.vmap(field, (None, 0))(params, grid) - true_field(grid)) ** 2))
        drift = jnp.abs(energy(path) - energy(s0)[:, None])
        out[name] = {"parameters": count(params), "train_loss": float(hist[-1]), "field_rmse": float(test),
                     "energy_error_end": np.asarray(drift[:, -50:].mean(1)).tolist(),
                     "position_rmse": np.asarray(jnp.sqrt(jnp.mean((path - truth)[..., 0] ** 2, 1))).tolist()}
        out[name + "_path"] = path
    ref = jnp.abs(energy(truth) - energy(s0)[:, None]).max()
    return out, truth, float(ref)


if __name__ == "__main__":
    a = args()
    seeds, rows, show = range(1 if a.quick else 10), [], None
    for seed in seeds:
        res, truth, ref = experiment(seed, 300 if a.quick else 6000, t_end=20.0 if a.quick else 100.0)
        paths = {n: res.pop(n + "_path") for n in ("plain", "hamiltonian")}
        rows.append(res)
        print(seed, {n: (round(float(np.median(r["energy_error_end"])), 4), round(r["field_rmse"], 4))
                     for n, r in res.items()}, "integrator", ref, flush=True)
        if seed == 0:
            i = int(np.argsort([np.median(np.abs(energy(p) - energy(p[0]))) for p in paths["plain"]])[len(truth) // 2])
            show = {n: np.asarray(p[i]).round(4).tolist() for n, p in {**paths, "true": truth}.items()}
    summary = {}
    for n in ("plain", "hamiltonian"):
        e = np.concatenate([r[n]["energy_error_end"] for r in rows])
        x = np.concatenate([r[n]["position_rmse"] for r in rows])
        summary[n] = {"parameters": rows[0][n]["parameters"], "median_energy_error": float(np.median(e)),
                      "p90_energy_error": float(np.percentile(e, 90)), "median_position_rmse_rad": float(np.median(x)),
                      "median_field_rmse": float(np.median([r[n]["field_rmse"] for r in rows]))}
    print(summary)
    save("hamiltonian_net", {"seeds": len(rows), "rollouts": len(rows) * 20, "noise": NOISE, "t_end": 100.0,
                             "sample_dt": 0.1, "integrator_energy_error": ref, "summary": summary, "example": show}, a)
