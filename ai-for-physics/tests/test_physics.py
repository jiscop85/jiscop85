"""Checks of the physics and of the claims in results/*.json. No training, runs in under a minute."""
import json
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import burgers_pinn as bp  # noqa: E402
import cartpole_swingup as cp  # noqa: E402
import hamiltonian_net as hn  # noqa: E402
import neural_operator as no  # noqa: E402
from aiphys.burgers import NU, exact, finite_volume, spectral_periodic  # noqa: E402
from aiphys.nets import init_mlp  # noqa: E402


def result(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- Burgers
def test_exact_solution_satisfies_the_equation():
    x, t, h = np.linspace(-0.9, 0.9, 19), 0.3, 1e-3
    u = exact(x, t)
    ut = (exact(x, t + h) - exact(x, t - h)) / (2 * h)
    ux = (exact(x + h, t) - exact(x - h, t)) / (2 * h)
    uxx = (exact(x + h, t) - 2 * u + exact(x - h, t)) / h ** 2
    assert np.max(np.abs(ut + u * ux - NU * uxx)) < 1e-3
    assert np.allclose(exact(x, 0.0), -np.sin(np.pi * x), atol=1e-5)


def test_finite_volume_is_second_order():
    err = []
    for n in (256, 512, 1024):
        x, t, u = finite_volume(nu=0.02, n=n, save=11)
        err.append(float(np.abs(u[-1] - exact(np.asarray(x), 1.0, nu=0.02)).max()))
    orders = np.log2(np.array(err[:-1]) / err[1:])
    assert np.all((orders > 1.8) & (orders < 2.2))


def test_spectral_solver_conserves_mean_and_converges():
    u0 = no.random_starts(jax.random.PRNGKey(3), 1)[0].astype(jnp.float64) + 0.3
    a, b = spectral_periodic(u0, 0.01, steps=1000), spectral_periodic(u0, 0.01, steps=2000)
    assert float(jnp.abs(a.mean() - u0.mean())) < 1e-10
    assert float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b)) < 1e-4


def test_viscosity_information_bound_matches_repeated_fits():
    """Spread of maximum-likelihood fits over 40 simulated data sets against the Cramer-Rao bound."""
    grid, err, bound = np.linspace(np.log(NU) - 0.06, np.log(NU) + 0.06, 13), [], []
    for seed in range(40):
        r = np.random.default_rng(1000 + seed)
        x, t = r.uniform(-1, 1, 1000), r.uniform(0, 1, 1000)
        u = exact(x, t) + 0.01 * r.normal(size=1000)
        fit = np.polyfit(grid - np.log(NU), [np.sum((exact(x, t, np.exp(v)) - u) ** 2) for v in grid], 2)
        err.append(-fit[1] / (2 * fit[0]))
        s = (exact(x, t, NU * 1.01) - exact(x, t, NU / 1.01)) / (2 * np.log(1.01))
        bound.append(0.01 / np.sqrt(np.sum(s ** 2)))
    assert np.std(err) == pytest.approx(np.mean(bound), rel=0.35)


def test_pinn_boundary_and_initial_values_are_exact():
    p = init_mlp(jax.random.PRNGKey(1), bp.SIZES)
    assert abs(bp.u_net(p, 0.3, 0.0) + np.sin(0.3 * np.pi)) < 1e-12
    assert abs(bp.u_net(p, 1.0, 0.7)) < 1e-12 and abs(bp.u_net(p, -1.0, 0.7)) < 1e-12


def test_pinn_residual_matches_finite_differences():
    p, h = init_mlp(jax.random.PRNGKey(1), bp.SIZES), 1e-4

    def u(x, t):
        return float(bp.u_net(p, x, t))
    x, t = 0.2, 0.6
    fd = ((u(x, t + h) - u(x, t - h)) / (2 * h) + u(x, t) * (u(x + h, t) - u(x - h, t)) / (2 * h)
          - 0.02 * (u(x + h, t) - 2 * u(x, t) + u(x - h, t)) / h ** 2)
    assert float(bp.residual(p, 0.02, x, t)) == pytest.approx(fd, abs=1e-5)


# ---------------------------------------------------------------- Hamiltonian network
def test_hamiltonian_network_conserves_its_own_energy_even_untrained():
    p = init_mlp(jax.random.PRNGKey(0), (2, 32, 32, 1))
    path = hn.rollout(lambda s: hn.hamiltonian_field(p, s), jnp.array([1.0, 0.2]), 20.0)
    h = jax.vmap(lambda s: hn.mlp(p, s)[0])(path)
    assert float(jnp.abs(h - h[0]).max()) < 1e-7


def test_sampled_states_have_the_requested_energy():
    e = hn.energy(hn.states(jax.random.PRNGKey(0), 500, 0.2, 1.5))
    assert float(e.min()) >= 0.2 - 1e-9 and float(e.max()) <= 1.5 + 1e-9


# ---------------------------------------------------------------- neural operator
def test_operator_layer_does_not_depend_on_the_grid():
    p = no.init(jax.random.PRNGKey(0), "fno")
    x = jnp.arange(512) / 512
    u = (jnp.sin(2 * jnp.pi * x) + 0.5 * jnp.cos(6 * jnp.pi * x))[None]
    fine, coarse = no.apply(p, u, "fno")[0, ::4], no.apply(p, u[:, ::4], "fno")[0]
    assert float(jnp.abs(fine - coarse).max()) < 5e-3


# ---------------------------------------------------------------- cart-pole
def test_simulator_conserves_energy_without_force():
    path = cp.simulate(jnp.zeros(200), jnp.array([0.0, 2.0, 0.0, 0.0]))
    e = jax.vmap(cp.energy)(path)
    assert float(jnp.abs(e - e[0]).max()) < 1e-5


def test_gradient_through_simulator_matches_finite_differences():
    d = jax.random.normal(jax.random.PRNGKey(5), (cp.N,))
    x, eps = 0.1 * jnp.ones(cp.N), 1e-6
    fd = (cp.cost(x + eps * d) - cp.cost(x - eps * d)) / (2 * eps)
    assert float(jax.grad(cp.cost)(x) @ d) == pytest.approx(float(fd), rel=1e-6)


def test_lqr_stabilises_the_upright_pole():
    k, a, b = cp.lqr()
    assert np.abs(np.linalg.eigvals(a)).max() > 1.05
    assert np.abs(np.linalg.eigvals(a - b @ k[None])).max() < 1


def test_saved_swing_up_reaches_the_top_in_the_independent_integrator():
    r = result("cartpole_swingup")
    s = cp.replay(np.array(r["force"][:cp.N]))[-1]
    assert abs(np.degrees(s[1] - np.pi)) < 1.0 and np.abs(np.array(r["path"])[:, 0]).max() <= cp.TRACK


# ---------------------------------------------------------------- published numbers
def test_published_results_support_the_readme():
    b, h, o = result("burgers_pinn"), result("hamiltonian_net"), result("neural_operator")
    assert b["pinn"]["relative_l2"] < 0.01 and b["finite_volume_1024"]["relative_l2"] < b["pinn"]["relative_l2"]
    s = h["summary"]
    assert s["hamiltonian"]["median_energy_error"] < s["plain"]["median_energy_error"] / 5
    fno, cnn = (o["models"][k]["relative_error_by_grid"] for k in ("fno", "cnn"))
    assert fno["512"] < 1.2 * fno["64"] and cnn["512"] > 5 * cnn["64"]
