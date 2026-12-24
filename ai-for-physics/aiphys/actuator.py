"""A position-controlled servo that swings a pendulum: motor, firmware, load and dry friction, differentiable in JAX.

The physics and the friction models M1 to M6 follow BAM (Duclusaud et al. 2024, https://github.com/Rhoban/bam) with the
controller model that MangDang published for the MD300 motor. Checked once against their own code (model M6, all 489
recordings): the mean errors agree to every digit shown, single positions within 1.3e-4 rad. The tests compare it with a
plain loop.
"""
import json
import zipfile

import jax
import jax.numpy as jnp
import numpy as np

URL = "https://github.com/mangdangroboticsclub/bam/releases/download/md300-data-v1/md300_logs.zip"
GRAVITY, DT, DEG = 9.80665, 0.005, np.pi / 180
KD_GAIN, DEADBAND = 2.87e-5, 0.1 * DEG

# name: (lowest, highest) value allowed in the identification, as published
BOUNDS = {"kt": (.4, 1.), "kt_emf": (.25, 1.2), "R": (8., 24.), "armature": (1e-5, 5e-3), "error_gain_ratio": (.7, 1.6),
          "kd_ratio": (0., 2.), "q_offset": (-.1, .1), "command_delay": (0., .05), "friction_base": (0., .2),
          "friction_viscous": (0., 1.), "friction_stribeck": (0., .2), "load_friction_base": (0., .5),
          "load_friction_stribeck": (0., 1.), "load_friction_motor": (0., .5), "load_friction_external": (0., .5),
          "load_friction_motor_stribeck": (0., 1.), "load_friction_external_stribeck": (0., 1.),
          "load_friction_motor_quad": (0., .01), "load_friction_external_quad": (0., .01),
          "dtheta_stribeck": (.1, 1.), "alpha": (1., 10.),
          # added here: relative change for every 10 degrees above 40 C (kt, R: linear; friction: exponential)
          "warm_kt": (-.2, .2), "warm_R": (-.2, .2), "warm_friction": (-1., 1.)}


# ------------------------------------------------------------------ recordings
def read_logs(archive, output):
    """All processed recordings of one motor output as arrays, read straight from the published archive."""
    logs = []
    with zipfile.ZipFile(archive) as z:
        for name in sorted(n for n in z.namelist() if f"id_{output}/processed/" in n and n.endswith(".json")):
            logs.append(json.loads(z.read(name)))
    n = max(len(g["entries"]) for g in logs)
    out = {k: np.zeros((len(logs), n), np.float32) for k in ("position", "goal_position", "torque_enable", "used")}
    for i, g in enumerate(logs):
        m = len(g["entries"])
        for k in ("position", "goal_position", "torque_enable"):
            out[k][i, :m] = [e[k] for e in g["entries"]]
            out[k][i, m:] = out[k][i, m - 1]
        out["used"][i, :m] = 1
    out["warmth"] = np.array([g["entries"][0]["temp"] for g in logs]) / 10 - 4        # known before the movement starts
    out["speed0"] = np.array([g["entries"][0]["speed"] for g in logs], np.float32)
    scale = np.array([g["at32_pwm_scale"] for g in logs])
    out["gain"] = np.array([g["kp"] for g in logs]) * scale / DEG
    out["damping"] = np.array([g["at32_kd_position"] for g in logs]) * KD_GAIN * scale / .001
    out["max_duty"] = np.minimum([g["at32_max_pwm_duty_cycle"] for g in logs], [g["cur_cap_ma"] for g in logs] * scale)
    out["volts"] = np.array([g["supply_v"] for g in logs])
    mass, arm, length = (np.array([g[k] for g in logs]) for k in ("mass", "arm_mass", "length"))
    out["inertia"], out["weight"] = (mass + arm / 3) * length ** 2, (mass + arm / 2) * GRAVITY * length
    out = {k: np.asarray(v, np.float32) for k, v in out.items()}
    info = {"kp": np.array([g["kp"] for g in logs]), "kind": np.array([g["trajectory"] for g in logs]),
            "load": out["weight"]}
    return out, info


def pick(logs, index):
    return {k: v[index] for k, v in logs.items()}


# ------------------------------------------------------------------ friction
def classical_friction(p, motor, external, speed, sign=None, warmth=None):
    """Largest friction torque of the models M1 to M6; terms that a model does not have are missing from ``p``."""
    def v(name):
        return p.get(name, 0.0)
    still = jnp.exp(-(jnp.abs(speed / p["dtheta_stribeck"]) + 1e-9) ** p["alpha"]) if "alpha" in p else 0.0
    gear = v("load_friction_base") * jnp.abs(external - motor)
    gear += jnp.abs(external * v("load_friction_external") - motor * v("load_friction_motor"))
    gear_still = v("load_friction_stribeck") * jnp.abs(external - motor)
    gear_still += jnp.abs(external * v("load_friction_external_stribeck") - motor * v("load_friction_motor_stribeck"))
    opposed, driven = jnp.sign(external) != jnp.sign(motor), jnp.abs(external) < jnp.abs(motor)
    quadratic = opposed * jnp.where(driven, v("load_friction_external_quad") * external ** 2,
                                    (jnp.abs(external) > jnp.abs(motor)) * v("load_friction_motor_quad") * motor ** 2)
    return (v("friction_base") + gear + still * (v("friction_stribeck") + gear_still + quadratic)
            + v("friction_viscous") * jnp.abs(speed))


# ------------------------------------------------------------------ simulation
def delayed(goal, delay):
    """The goal sequence, shifted by a time that need not be a whole number of steps."""
    n = goal.shape[-1]
    whole = jnp.floor(delay / DT)
    part, i = delay / DT - whole, jnp.arange(n)
    now, before = (jnp.clip(i - whole.astype(int) - k, 0, n - 1) for k in (0, 1))
    return (1 - part) * goal[..., now] + part * goal[..., before]


def simulate(p, logs, friction=classical_friction, extra=None, memory=0):
    """Positions that the model predicts from the commands alone, for a batch of recordings.

    friction(p, motor, external, speed, sign, warmth): largest friction torque; ``sign`` is the direction it resists.
    extra(p, memory, q, speed, motor, external): an additional torque and the next memory, see ``friction_learning.py``.
    """
    goal = delayed(logs["goal_position"], p["command_delay"])
    inertia, warmth = logs["inertia"] + p["armature"], logs["warmth"]
    kt, kt_emf = (p[k] * (1 + p.get("warm_kt", 0.0) * warmth) for k in ("kt", "kt_emf"))
    resistance = p["R"] * (1 + p.get("warm_R", 0.0) * warmth)

    def step(state, now):
        q, w, m = state
        goal, on = now
        angle = q + p["q_offset"]
        external = -logs["weight"] * jnp.sin(angle)
        error = goal - q
        error = error - jnp.clip(error, -DEADBAND, DEADBAND)
        duty = error * logs["gain"] * p["error_gain_ratio"] - logs["damping"] * p["kd_ratio"] * w
        duty = jnp.clip(duty, -logs["max_duty"], logs["max_duty"]) * on
        motor = kt * (logs["volts"] * duty - kt_emf * w) / resistance
        total = motor + external
        if extra is not None:
            torque, m = extra(p, m, q, w, motor, external)
            total = total + torque
        stop = inertia / DT * w + total                                   # torque that would stop the joint in one step
        limit = friction(p, motor, external, w, jnp.sign(stop), warmth)
        limit = limit * jnp.exp(p.get("warm_friction", 0.0) * warmth)
        w_next = jnp.clip(w + DT / inertia * (total - jnp.clip(stop, -limit, limit)), -100, 100)
        return (q + DT * w_next, w_next, m), q

    n = len(logs["speed0"])
    start = (logs["position"][:, 0], logs["speed0"], jnp.zeros((n, memory)))
    return jax.lax.scan(step, start, (goal.T, logs["torque_enable"].T))[1].T


def error(p, logs, **model):
    """Mean absolute position error of every recording, in radians."""
    d = jnp.abs(simulate(p, logs, **model) - logs["position"]) * logs["used"]
    return d.sum(1) / logs["used"].sum(1)
