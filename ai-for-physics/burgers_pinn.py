"""Physics-informed neural network for the Burgers equation, forward and inverse.

Forward: solve u_t + u u_x = nu u_xx (nu = 0.01/pi, a steep front forms at x = 0) from the equation alone.
Inverse: recover the unknown viscosity from 1000 noisy point measurements.
Both are compared with the exact Cole-Hopf solution and with a classical method doing the same job.

    python burgers_pinn.py [--quick]
"""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

from aiphys.burgers import NU, exact, finite_volume  # noqa: E402
from aiphys.nets import adam, count, init_mlp, lbfgs, mlp  # noqa: E402
from aiphys.report import args, rel_l2, save, timed  # noqa: E402

SIZES = (2, 32, 32, 32, 32, 1)


def u_net(params, x, t):
    """Initial and boundary values hold exactly by construction, so only the equation is left to learn."""
    n = mlp(params, jnp.stack([x, 2 * t - 1]))[0]
    return -jnp.sin(jnp.pi * x) * jnp.exp(-t) + t * (1 - x ** 2) * n


def residual(params, nu, x, t):
    u_x = jax.grad(u_net, 1)
    u, ut = jax.jvp(lambda s: u_net(params, x, s), (t,), (1.0,))
    ux, uxx = jax.jvp(lambda s: u_x(params, s, t), (x,), (1.0,))
    return ut + u * ux - nu * uxx


def collocation(rng, n):
    """Half uniform, half concentrated where the front forms."""
    x = np.concatenate([rng.uniform(-1, 1, n // 2), np.clip(rng.normal(0, 0.08, n - n // 2), -1, 1)])
    return jnp.array(x), jnp.array(rng.uniform(0, 1, n))


def physics_loss(params, nu, x, t):
    return jnp.mean(jax.vmap(residual, (None, None, 0, 0))(params, nu, x, t) ** 2)


def forward(steps, polish, n=6000):
    rng = np.random.default_rng(0)
    x, t = collocation(rng, n)
    params = init_mlp(jax.random.PRNGKey(0), SIZES)
    params, h1 = adam(lambda p, _: physics_loss(p, NU, x, t), params, steps, 2e-3)
    params, h2 = lbfgs(lambda p: physics_loss(p, NU, x, t), params, polish)
    return params, np.concatenate([h1, h2])


def inverse(steps, polish, noise, seed, n_data=1000, n=4000):
    """Unknown viscosity: learn log(nu) together with the network from noisy samples of u."""
    rng = np.random.default_rng(100 + seed)
    xd, td = rng.uniform(-1, 1, n_data), rng.uniform(0, 1, n_data)
    ud = exact(xd, td) + noise * rng.normal(size=n_data)
    x, t = collocation(rng, n)
    xj, tj, uj = map(jnp.array, (xd, td, ud))

    def loss(q, _=None):
        fit = jax.vmap(u_net, (None, 0, 0))(q["net"], xj, tj) - uj
        return 10 * jnp.mean(fit ** 2) + physics_loss(q["net"], jnp.exp(q["log_nu"]), x, t)
    q = {"net": init_mlp(jax.random.PRNGKey(seed), SIZES), "log_nu": jnp.log(jnp.array(0.02))}
    q, _ = adam(loss, q, steps, 2e-3)
    q, _ = lbfgs(loss, q, polish)

    @jax.jit
    def misfit(nu):                                     # classical route: fit the solver to the same data
        xs, ts, u = finite_volume(nu, n=1024, save=101, nu_max=0.02)
        idx = [(tj / (ts[1] - ts[0])), (xj + 1) / (xs[1] - xs[0])]
        return jnp.mean((jax.scipy.ndimage.map_coordinates(u, idx, order=1) - uj) ** 2)
    scan = np.linspace(np.log(1e-3), np.log(2e-2), 25)  # coarse scan first: the misfit can have local minima
    i = int(np.clip(np.argmin([float(misfit(np.exp(v))) for v in scan]), 1, 23))
    best = minimize_scalar(lambda v: float(misfit(np.exp(v))), bounds=(scan[i - 1], scan[i + 1]),
                           method="bounded", options={"xatol": 1e-5})
    # Cramer-Rao bound: smallest relative standard error any unbiased method can reach with these measurements
    sens = (exact(xd, td, NU * 1.01) - exact(xd, td, NU / 1.01)) / (2 * np.log(1.01))
    return float(jnp.exp(q["log_nu"])), float(np.exp(best.x)), float(noise / np.sqrt(np.sum(sens ** 2)))


if __name__ == "__main__":
    a = args()
    xs, ts = np.linspace(-1, 1, 257), np.linspace(0, 1, 101)
    X, TT = np.meshgrid(xs, ts)
    ref = exact(X, TT)
    (params, hist), t_train = timed(lambda: forward(*((300, 100) if a.quick else (6000, 5000))))
    pred = np.array(jax.jit(jax.vmap(u_net, (None, 0, 0)))(params, jnp.array(X.ravel()), jnp.array(TT.ravel())))
    pred = pred.reshape(X.shape)
    solve = jax.jit(lambda: finite_volume(n=1024))
    solve()
    (_, _, ufv), t_fv = timed(solve)
    ufv = np.array(ufv)[:, ::4]
    out = {"nu": NU, "network_parameters": count(params), "pinn": {
        "relative_l2": rel_l2(pred, ref), "max_error": float(np.abs(pred - ref).max()), "train_seconds": t_train,
        "final_loss": float(hist[-1])},
        "finite_volume_1024": {"relative_l2": rel_l2(ufv, ref), "max_error": float(np.abs(ufv - ref).max()),
                               "seconds": t_fv}, "inverse": []}
    print(out)
    for noise in (0.01, 0.05):
        for seed in range(1 if a.quick else 5):
            (nu_p, nu_c, bound), sec = timed(lambda: inverse(*((200, 50) if a.quick else (3000, 1500)), noise, seed))
            row = {"noise": noise, "seed": seed, "pinn_error": nu_p / NU - 1, "solver_fit_error": nu_c / NU - 1,
                   "best_possible_std": bound, "seconds": sec}
            print(row, flush=True)
            out["inverse"].append(row)
    out["inverse_summary"] = []
    for z in (0.01, 0.05):
        g = [q for q in out["inverse"] if q["noise"] == z]
        out["inverse_summary"].append({"noise": z, "runs": len(g), **{
            k: float(np.median(np.abs([q[k] for q in g])))
            for k in ("pinn_error", "solver_fit_error", "best_possible_std")}})
    print(out["inverse_summary"])
    k = [25, 50, 99]
    out["profiles"] = {"x": xs[::2].round(4).tolist(), "t": ts[k].tolist(), "exact": ref[k][:, ::2].round(4).tolist(),
                       "pinn": pred[k][:, ::2].round(4).tolist()}
    fine = np.linspace(-1, 1, 161)
    out["field"] = exact(*np.meshgrid(fine, np.linspace(0, 1, 61))).round(3).tolist()
    save("burgers_pinn", out, a)
