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
import flow_closure as fc  # noqa: E402
import friction_learning as fr  # noqa: E402
import hamiltonian_net as hn  # noqa: E402
import neural_operator as no  # noqa: E402
from aiphys import actuator as ac  # noqa: E402
from aiphys import flow2d as fl  # noqa: E402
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


# ---------------------------------------------------------------- two-dimensional flow
def test_flow_solver_reproduces_a_decaying_vortex_lattice(monkeypatch):
    """Without forcing, w = 2 cos x cos y only decays: advection vanishes and the exact rate is 2 nu + drag."""
    n = 32
    x = np.arange(n) * 2 * np.pi / n
    w0 = 2 * np.cos(x)[:, None] * np.cos(x)[None]
    ops = list(fl.operators(n))
    ops[5] = 0 * ops[5]
    monkeypatch.setattr(fl, "operators", lambda m: ops)
    w = jnp.fft.irfft2(fl.advance(jnp.fft.rfft2(jnp.array(w0)), n, 100, 0.02), (n, n))
    assert np.allclose(w, w0 * np.exp(-(2 * fl.NU + fl.DRAG) * 2.0), atol=1e-10)


def test_flow_time_stepping_is_fourth_order():
    w = fl.random_flow(jax.random.PRNGKey(0), 32).astype(jnp.complex128)
    ref = fl.advance(w, 32, 1600, 1.0 / 1600)
    err = [float(jnp.abs(fl.advance(w, 32, k, 1.0 / k) - ref).max()) for k in (50, 100, 200)]
    orders = np.log2(np.array(err[:-1]) / err[1:])
    assert np.all((orders > 3.6) & (orders < 4.4))


def test_energy_spectrum_adds_up_to_the_kinetic_energy():
    w = fl.random_flow(jax.random.PRNGKey(1), 64)
    u, v = fl.velocity(w, 64)
    assert fl.energy_spectrum(w, 64).sum() == pytest.approx(float(0.5 * jnp.mean(u ** 2 + v ** 2)), rel=1e-3)


def test_resampling_keeps_the_resolved_modes():
    w = fl.random_flow(jax.random.PRNGKey(2), 64)
    back = fl.resample(fl.resample(w, 64, 128), 128, 64)
    assert np.allclose(back, w, atol=1e-3)
    x64, x128 = jnp.fft.irfft2(w, (64, 64)), jnp.fft.irfft2(fl.resample(w, 64, 128), (128, 128))
    assert np.allclose(x64, x128[::2, ::2], atol=1e-4)


def test_correction_is_periodic_and_conserves_mean_vorticity():
    net = fc.init(jax.random.PRNGKey(0), 8, 3)
    w = fl.random_flow(jax.random.PRNGKey(3), 32)
    out = fc.correct(net, w, 32)
    assert abs(complex(out[0, 0] - w[0, 0])) < 1e-5
    fast = fc.correct(net, w, 32, fc.conv3x3_fast)
    assert np.allclose(out, fast, atol=1e-3)

    def shifted(z):
        return jnp.fft.rfft2(jnp.roll(jnp.fft.irfft2(z, (32, 32)), (5, 9), (0, 1)))
    assert np.allclose(fc.correct(net, shifted(w), 32), shifted(out), atol=1e-2)


def test_saved_network_improves_the_coarse_solver_on_a_new_flow():
    """A fresh flow, from high-resolution solver to correction: one interval of 0.16 time units."""
    w = fl.advance(fl.random_flow(jax.random.PRNGKey(99), 128), 128, 1500, 0.01)
    w = fl.advance(fl.resample(w, 128, 256), 256, 200, 0.005)
    truth = fl.resample(fl.advance(w, 256, 32, 0.005), 256, 64)
    k = fl.steps_for(64, fc.SPAN)
    plain = fl.advance(fl.resample(w, 256, 64), 64, k, fc.SPAN / k)
    fixed = fc.correct(fc.load_net(64)[0], plain, 64)
    assert float(jnp.linalg.norm(fixed - truth)) < 0.7 * float(jnp.linalg.norm(plain - truth))


# ---------------------------------------------------------------- servo friction
def servo_log(n=400, on=1.0, warmth=0.0):
    """An invented recording: a pendulum follows a sine for 1.5 s, then the motor is switched off."""
    t = np.arange(n) * .005
    log = {"goal_position": 1.2 * np.sin(3 * t), "torque_enable": np.where(t < 1.5, on, 0.0), "position": 0 * t + .3,
           "used": 0 * t + 1, "speed0": .5, "gain": 6.9, "damping": .0115, "max_duty": .99, "volts": 12.,
           "warmth": warmth, "inertia": .0036, "weight": .24}
    return {k: np.asarray(v, float)[None] for k, v in log.items()}


def test_servo_simulator_equals_a_plain_loop():
    """The equations of the published model M6, written a second time without JAX."""
    p, g = fr.PUBLISHED["m6"][1], {k: v[0] for k, v in servo_log().items()}
    q, w, out = .3, .5, []
    goal = np.asarray(ac.delayed(g["goal_position"], p["command_delay"]))
    for k in range(len(goal)):
        out.append(q)
        gap = goal[k] - q
        gap = 0 if abs(gap) < ac.DEADBAND else gap - np.sign(gap) * ac.DEADBAND
        duty = np.clip(gap * g["gain"] * p["error_gain_ratio"] - g["damping"] * p["kd_ratio"] * w, -.99, .99)
        motor = p["kt"] * (12 * duty * g["torque_enable"][k] - p["kt_emf"] * w) / p["R"]
        load = -g["weight"] * np.sin(q + p["q_offset"])
        still = np.exp(-abs(w / p["dtheta_stribeck"]) ** p["alpha"])
        limit = p["friction_base"] + p["friction_viscous"] * abs(w) + still * p["friction_stribeck"]
        limit += abs(load * p["load_friction_external"] - motor * p["load_friction_motor"])
        limit += still * abs(load * p["load_friction_external_stribeck"] - motor * p["load_friction_motor_stribeck"])
        if np.sign(load) != np.sign(motor):
            limit += still * (p["load_friction_external_quad"] * load ** 2 if abs(load) < abs(motor)
                              else p["load_friction_motor_quad"] * motor ** 2)
        inertia = g["inertia"] + p["armature"]
        stop = inertia / .005 * w + motor + load
        w += .005 / inertia * (motor + load - np.sign(stop) * min(abs(stop), limit))
        q += .005 * w
    assert np.abs(np.asarray(ac.simulate(p, servo_log()))[0] - out).max() < 1e-7


def test_learned_friction_is_mirror_symmetric_and_only_resists():
    p = {**fr.load_models(1, fr.BEST)[0], "q_offset": 0.0}
    log = servo_log(warmth=.7)
    mirrored = {**log, **{k: -log[k] for k in ("goal_position", "position", "speed0")}}
    model = fr.VARIANTS["network friction + torque"]["model"]
    assert np.allclose(ac.simulate(p, log, **model), -ac.simulate(p, mirrored, **model), atol=1e-9)
    x = jax.random.normal(jax.random.PRNGKey(0), (500, 5))
    assert (fr.network_friction(p, *x.T[:3], jnp.sign(x[:, 3]), x[:, 4]) >= 0).all()


def test_joint_sticks_when_friction_is_larger_than_the_load():
    log = {**servo_log(on=0.0), "speed0": np.zeros(1)}
    p = {**fr.START, "kt": .7, "friction_base": .1}
    assert np.ptp(ac.simulate(p, log)) < 1e-5                                           # 0.24 sin(0.3) = 0.071 Nm
    assert np.ptp(ac.simulate({**p, "friction_base": .05}, log)) > .05


def test_held_out_recordings_are_not_used_for_training():
    info = {"kp": np.array([40, 120, 160, 120, 80]), "load": np.array([.1, .1, .45, .45, .2])}
    for test in ("gain", "load"):
        train, held_out = fr.split(info, test)
        assert not (train & held_out).any() and not train[info["kp"] == 120].any()
    assert held_out.tolist() == [False, False, True, False, False]


# ---------------------------------------------------------------- published numbers
def test_published_results_support_the_readme():
    b, h, o = result("burgers_pinn"), result("hamiltonian_net"), result("neural_operator")
    assert b["pinn"]["relative_l2"] < 0.01 and b["finite_volume_1024"]["relative_l2"] < b["pinn"]["relative_l2"]
    s = h["summary"]
    assert s["hamiltonian"]["median_energy_error"] < s["plain"]["median_energy_error"] / 5
    flow = {m["name"]: m for m in result("flow_closure")["methods"]}
    assert flow["Learned 64"]["valid_time"] > flow["Classical 64"]["valid_time"] + 0.8
    assert flow["Learned 64"]["speedup"] < 1 < flow["Learned 64"]["speedup_if_correction_were_free"]
    friction = result("friction_learning")["tests"]["gain"]
    assert [round(x, 1) for x in friction["methods"]["published M6"]["by_output"]] == [17.1, 12.1, 15.7]
    against = [g for g in friction["gain"] if g["to"] == fr.BEST]
    assert len(against) == 6 and all(g["interval"][0] > 0 for g in against)      # better than every classical model
    mean = {k: v["all"] for k, v in friction["methods"].items()}
    assert mean[fr.BEST] < mean[fr.BASE] < mean["published M3"] == min(v for k, v in mean.items() if "published" in k)
    fno, cnn = (o["models"][k]["relative_error_by_grid"] for k in ("fno", "cnn"))
    assert fno["512"] < 1.2 * fno["64"] and cnn["512"] > 5 * cnn["64"]
