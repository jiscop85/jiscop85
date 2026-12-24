"""Learned friction for a real servo motor, compared with the published friction models.

    python friction_learning.py check     downloads the recordings and repeats the main comparison with the saved models
    python friction_learning.py run       fits everything again (more than an hour on two cores)
    python friction_learning.py summary   after ``run``: results/friction_learning.json and friction_models.npz

The recordings (58 MB) come from the release that MangDang published; they are not part of this repository.
"""
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from aiphys.actuator import BOUNDS, URL, error, pick, read_logs, simulate
from aiphys.report import RESULTS

MOTOR = ("kt", "kt_emf", "R", "armature", "error_gain_ratio", "kd_ratio", "q_offset", "command_delay")
WARM = ("warm_kt", "warm_R", "warm_friction")
TORQUE, SPEED = 0.3, 3.0                   # typical sizes, to scale the network inputs [Nm, rad/s]
MEMORY = 4


# ------------------------------------------------------------------ parameters
def free(p):
    """Physical parameters as unbounded numbers, so that no step can leave the allowed range."""
    out = {}
    for k, x in p.items():
        a, b = BOUNDS[k]
        u = np.clip((x - a) / (b - a), 1e-3, 1 - 1e-3)
        out[k] = jnp.float32(np.log(u / (1 - u)))
    return out


def physical(z):
    return {k: BOUNDS[k][0] + (BOUNDS[k][1] - BOUNDS[k][0]) * jax.nn.sigmoid(x) for k, x in z.items()}


def mlp_init(key, sizes, last=1.0, bias=0.0):
    ks = jax.random.split(key, len(sizes) - 1)
    layers = [(jax.random.normal(k, (a, b)) / jnp.sqrt(a), jnp.zeros(b)) for k, a, b in zip(ks, sizes[:-1], sizes[1:])]
    return layers[:-1] + [(layers[-1][0] * last, layers[-1][1] + jnp.asarray(bias))]


def mlp(layers, x):
    for w, b in layers[:-1]:
        x = jnp.tanh(x @ w + b)
    return x @ layers[-1][0] + layers[-1][1]


# ------------------------------------------------------------------ learned parts
def network_friction(p, motor, external, speed, sign, warmth):
    """Friction limit = c0 + c1 |motor| + c2 |external| + c3 |speed|, where a network sets the positive coefficients.

    It sees the state from the side of the movement (everything times ``sign``), so left and right are the same by
    construction. Friction can still only resist the movement: this part cannot create energy."""
    m, e, w = sign * motor / TORQUE, sign * external / TORQUE, sign * speed / SPEED
    x = jnp.stack([m, e, w, jnp.tanh(5 * w), jnp.tanh(30 * w), p.get("use_warmth", 0.0) * warmth], -1)
    c = jax.nn.softplus(mlp(p["friction"], x))
    return .02 * c[..., 0] + .2 * c[..., 1] * jnp.abs(motor) + .2 * c[..., 2] * jnp.abs(external) \
        + .02 * c[..., 3] * jnp.abs(speed)


def odd(layers, x):
    """Network that changes sign with its input: a mirrored movement gives a mirrored torque."""
    return (mlp(layers, x) - mlp(layers, -x)) / 2


def network_torque(p, memory, q, speed, motor, external):
    """A free additional torque with a small memory, for what a friction limit cannot express."""
    x = jnp.concatenate([jnp.stack([motor / TORQUE, external / TORQUE, speed / SPEED, jnp.tanh(10 * speed)], -1),
                         memory], -1)
    y = odd(p["torque"], x)
    return .1 * y[..., 0], memory + .1 * (jnp.tanh(y[..., 1:]) - memory)


def no_friction(p, motor, external, speed, sign, warmth):
    return 0.0 * speed


SMALL = -2.0                                # start of the coefficients: softplus(-2) = 0.13
VARIANTS = {
    "classical": dict(model={}),
    "network friction": dict(model={"friction": network_friction}),
    "network friction + torque": dict(model={"friction": network_friction, "extra": network_torque, "memory": MEMORY}),
    "network without friction law": dict(model={"friction": no_friction, "extra": network_torque, "memory": MEMORY}),
}
# start of the motor parameters for the networks: general values of the published tool, not fitted to any recording
START = {"kt": .68, "kt_emf": .6, "R": 11., "armature": 3e-4, "error_gain_ratio": 1., "kd_ratio": 1., "q_offset": 0.,
         "command_delay": .002}
PUBLISHED = {m: {int(o): p for o, p in outputs.items()}
             for m, outputs in json.loads((RESULTS / "friction_published.json").read_text()).items() if m != "source"}


def initial(variant, key, warm=False, start=START, width=24):
    a, b = jax.random.split(key)
    motor = free(start)
    if warm:
        motor.update(free(dict.fromkeys(WARM, 0.0)))
    nets = {}
    if "network friction" in variant:
        nets["friction"] = mlp_init(a, [6, width, width, 4], .1, [SMALL, 1., .3, SMALL])
    if "torque" in variant or "without" in variant:
        nets["torque"] = mlp_init(b, [4 + MEMORY, width, width, 1 + MEMORY], .1)
    return {"motor": motor, "nets": nets}


def assemble(z):
    p = {**physical(z["motor"]), **z["nets"]}
    return {**p, "use_warmth": 1.0} if "warm_R" in p else p


# ------------------------------------------------------------------ training
def fit(variant, logs, steps=600, seed=0, warm=False, start=START, rate=3e-3, batch=48, watch=None, every=100):
    """Minimises the position error of complete simulated recordings. ``watch``: recordings to report on, not used."""
    key = jax.random.PRNGKey(seed)
    model, z = VARIANTS[variant]["model"], initial(variant, key, warm, start)
    schedule = optax.cosine_decay_schedule(rate, steps, .02)
    optimiser = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(schedule))
    state, rng, n = optimiser.init(z), np.random.default_rng(seed), len(logs["speed0"])

    @jax.jit
    def update(z, state, b):
        value, g = jax.value_and_grad(lambda z: error(assemble(z), b, **model).mean() * 100)(z)
        g = jax.tree.map(lambda x: jnp.nan_to_num(x), g)
        change, state = optimiser.update(g, state)
        return optax.apply_updates(z, change), state, value
    score = jax.jit(lambda z, b: error(assemble(z), b, **model))
    history = []
    for i in range(steps):
        z, state, _ = update(z, state, pick(logs, rng.choice(n, min(batch, n), replace=False)))
        if watch is not None and (i + 1) % every == 0:
            history.append((i + 1, float(score(z, logs).mean() * 1e3), float(score(z, watch).mean() * 1e3)))
    return z, history


def predict_error(variant, z, logs):
    """Error of each recording in milliradians."""
    return np.asarray(error(assemble(z), logs, **VARIANTS[variant]["model"])) * 1e3


# ------------------------------------------------------------------ experiment
METHODS = {                                     # name: (variant, knows the temperature)
    "M6": ("classical", False), "M6, temperature": ("classical", True),
    "network friction, temperature": ("network friction", True),
    "network friction + torque": ("network friction + torque", False),
    "network friction + torque, temperature": ("network friction + torque", True),
    "network without friction law, temperature": ("network without friction law", True),
    "M3": ("classical", False), "M3, temperature": ("classical", True),
    "M5": ("classical", False), "M5, temperature": ("classical", True),
}
OUTPUTS, SEEDS, HEAVY = (1, 2, 3), (0, 1, 2), 0.40


def split(info, test):
    """Training and test recordings. The published hold-out is the gain 120, never used for training here either.

    gain: test on the gain 120, all loads. load: test on the heaviest loads, which are then left out of training."""
    new_gain, heavy = info["kp"] == 120, info["load"] > HEAVY
    return (~new_gain, new_gain) if test == "gain" else (~new_gain & ~heavy, ~new_gain & heavy)


def download(folder):
    archive = folder / "md300_logs.zip"
    if not archive.exists():
        folder.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, archive.with_suffix(".part"))
        archive.with_suffix(".part").rename(archive)
    return archive


def job(archive, folder, output, test, name, seed):
    f = folder / f"{output}-{test}-{list(METHODS).index(name)}-{seed}.json"
    if f.exists():
        return
    logs, info = read_logs(archive, output)
    train, held_out = split(info, test)
    variant, warm = METHODS[name]
    # The classical model needs a good start, or the search ends in a poor local minimum. It gets the published
    # solution, for the unseen loads that of the next motor output, because its own was fitted to these loads.
    first = START
    if variant == "classical":
        first = PUBLISHED[name[:2].lower()][output if test == "gain" else output % 3 + 1]
    start = time.time()
    z, _ = fit(variant, pick(logs, train), seed=seed, warm=warm, start=first)
    e = predict_error(variant, z, logs)
    f.write_text(json.dumps({"output": output, "test": test, "method": name, "seed": seed, "train": e[train].tolist(),
                             "errors": e[held_out].tolist(), "seconds": time.time() - start,
                             "motor": {k: float(v) for k, v in physical(z["motor"]).items()},
                             "nets": jax.tree.map(lambda x: np.asarray(x).tolist(), z["nets"])}))
    print(f"{output} {test:5} {name:42} {seed}  train {e[train].mean():5.1f}  test {e[held_out].mean():5.1f} mrad  "
          f"{time.time() - start:.0f} s", flush=True)


def run(folder):
    archive = download(folder)
    jobs = [(o, t, n, s) for s in SEEDS for t in ("gain", "load") for n in METHODS for o in OUTPUTS]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda j: job(archive, folder, *j), jobs))


def repeats(logs, info):
    """How far the real motor is from itself when the same command is played again, and how warm it was."""
    out, seen = [], {}
    for i in range(len(info["kp"])):
        key = (info["kp"][i], info["kind"][i], round(float(info["load"][i]), 4), round(float(logs["inertia"][i]), 7))
        if key in seen:
            j, both = seen[key], logs["used"][i] * logs["used"][seen[key]]
            if np.abs((logs["goal_position"][i] - logs["goal_position"][j]) * both).max() < 2e-3:
                d = float((np.abs(logs["position"][i] - logs["position"][j]) * both).sum() / both.sum() * 1e3)
                out.append({"first": j, "second": i, "kind": str(key[1]), "gain": float(key[0]), "load": key[2],
                            "difference": d, "temperature": [float(logs["warmth"][n] * 10 + 40) for n in (j, i)]})
        seen[key] = i
    return out


def fits_that_count(jobs, output, test, name):
    """Networks: every seed, their errors are averaged. Classical models: the fit with the smallest *training* error,
    because their search sometimes gets stuck, which says nothing about the model. This favours the classical models."""
    fits = [j for j in jobs if (j["output"], j["test"], j["method"]) == (output, test, name)]
    if name.startswith(CLASSICAL):
        return [min(fits, key=lambda j: np.mean(j["train"]))]
    return sorted(fits, key=lambda j: j["seed"])


def chosen(jobs, output, test, name):
    return np.array([j["errors"] for j in fits_that_count(jobs, output, test, name)])


def compare(a, b, group, repeats=20000):
    """How much smaller the error b is than a on the same recordings.

    The interval (95 %, bootstrap) draws whole groups. A group is one load on one motor output: recordings of the same
    load are related and do not count as independent."""
    d, names = a - b, np.unique(group)
    total, count = (np.array([f(d[group == g]) for g in names]) for f in (np.sum, len))
    i = np.random.default_rng(0).integers(len(names), size=(repeats, len(names)))
    low, high = np.percentile(total[i].sum(1) / count[i].sum(1), [2.5, 97.5])
    return {"mean": float(d.mean()), "interval": [float(low), float(high)], "groups": len(names),
            "better": float((d > 0).mean()), "median": float(np.median(d))}


CLASSICAL = ("M3", "M5", "M6")
BASE, BEST = "M6, temperature", "network friction + torque, temperature"


def parameters(fit):
    """Model parameters from a stored fit."""
    nets = {k: [tuple(jnp.asarray(x, jnp.float32) for x in layer) for layer in v] for k, v in fit["nets"].items()}
    p = {**{k: jnp.float32(v) for k, v in fit["motor"].items()}, **nets}
    return {**p, "use_warmth": 1.0} if "warm_R" in p else p


def save_models(jobs):
    """The fits behind the main comparison: test on the unseen gain, both models with temperature."""
    flat = {}
    for o in OUTPUTS:
        for name in (BASE, BEST):
            for i, j in enumerate(fits_that_count(jobs, o, "gain", name)):
                key = f"{o}/{'classical' if name == BASE else 'network'}/{i}"
                flat.update({f"{key}/motor/{k}": np.float32(v) for k, v in j["motor"].items()})
                flat.update({f"{key}/{net}/{n}/{w}": np.asarray(x, np.float32) for net, layers in j["nets"].items()
                             for n, layer in enumerate(layers) for w, x in zip("wb", layer)})
    np.savez_compressed(RESULTS / "friction_models.npz", **flat)


def load_models(output, name):
    """Parameters of the saved models, ready for ``simulate``."""
    f, short = np.load(RESULTS / "friction_models.npz"), "classical" if name == BASE else "network"
    out = []
    for i in SEEDS:
        prefix = f"{output}/{short}/{i}/"
        keys = [k[len(prefix):] for k in f.files if k.startswith(prefix)]
        if not keys:
            break
        motor = {k.split("/")[1]: float(f[prefix + k]) for k in keys if k.startswith("motor/")}
        nets = {net: [(f[f"{prefix}{net}/{n}/w"], f[f"{prefix}{net}/{n}/b"]) for n in range(3)]
                for net in {k.split("/")[0] for k in keys} - {"motor"}}
        out.append(parameters({"motor": motor, "nets": nets}))
    return out


def check(folder):
    """Repeats the main comparison without training."""
    archive = download(folder)
    published = json.loads((RESULTS / "friction_learning.json").read_text())["tests"]["gain"]["methods"]
    for name in (BASE, BEST):
        for i, o in enumerate(OUTPUTS):
            logs, info = read_logs(archive, o)
            test = pick(logs, split(info, "gain")[1])
            e = np.mean([np.asarray(error(p, test, **VARIANTS[METHODS[name][0]]["model"])) * 1e3
                         for p in load_models(o, name)])
            print(f"motor output {o}  {name:40} {e:6.2f} mrad   published here {published[name]['by_output'][i]:6.2f}")


def summary(folder):
    archive = download(folder)
    jobs = [json.loads(f.read_text()) for f in sorted(folder.glob("*.json"))]
    expected = len(OUTPUTS) * 2 * len(METHODS) * len(SEEDS)
    if len(jobs) != expected:
        raise SystemExit(f"{len(jobs)} of {expected} fits found")
    out = {"tests": {}, "repeats": {}, "motor": {}, "examples": []}
    all_logs = {o: read_logs(archive, o) for o in OUTPUTS}
    for test in ("gain", "load"):
        errors, table = {}, {}
        for name in METHODS:
            runs = {o: chosen(jobs, o, test, name) for o in OUTPUTS}
            errors[name] = np.concatenate([r.mean(0) for r in runs.values()])
            table[name] = {"by_output": [float(r.mean()) for r in runs.values()], "all": float(errors[name].mean()),
                           "median": float(np.median(errors[name])),
                           "seed_spread": float(np.std([np.concatenate([r[s % len(r)] for r in runs.values()]).mean()
                                                        for s in range(len(SEEDS))], ddof=1))}
        if test == "gain":                              # the published parameters have seen the heavy loads
            for m, p in PUBLISHED.items():
                e = [np.asarray(error(p[o], pick(logs, split(info, test)[1]))) * 1e3
                     for o, (logs, info) in all_logs.items()]
                name = f"published {m.upper()}"
                errors[name] = np.concatenate(e)
                table[name] = {"by_output": [float(x.mean()) for x in e], "all": float(errors[name].mean()),
                               "median": float(np.median(errors[name])), "seed_spread": 0.0}
        loads = [(o, info["load"][split(info, test)[1]]) for o, (_, info) in all_logs.items()]
        group = np.array([f"{o} {x:.4f}" for o, values in loads for x in values])
        pairs = [(f"{m}{x}", y) for m in CLASSICAL for x, y in (("", f"{m}, temperature"), (", temperature", BEST))]
        pairs += [(f"published {m}", BEST) for m in CLASSICAL if test == "gain"]
        out["tests"][test] = {"recordings": len(group), "methods": table, "gain": [
            {"from": a, "to": b, **compare(errors[a], errors[b], group)} for a, b in pairs]}
    for o, (logs, info) in all_logs.items():
        out["repeats"][o] = repeats(logs, info)
        for x in out["repeats"][o]:                         # the part of the difference that the models do not predict
            two = pick(logs, [x["first"], x["second"]])
            both = two["used"][0] * two["used"][1]
            for key, name in (("left_classical", BASE), ("left_network", BEST)):
                q = np.mean([np.asarray(simulate(parameters(j), two, **VARIANTS[METHODS[name][0]]["model"]))
                             for j in fits_that_count(jobs, o, "gain", name)], axis=0)
                left = (two["position"][1] - two["position"][0]) - (q[1] - q[0])
                x[key] = float((np.abs(left) * both).sum() / both.sum() * 1e3)
        out["motor"][o] = {k: fits_that_count(jobs, o, "gain", BASE)[0]["motor"][k] for k in WARM}
    # one example: the pair of repeated runs with the largest temperature difference
    o, r = max(((o, r) for o, rs in out["repeats"].items() for r in rs),
               key=lambda z: abs(np.subtract(*z[1]["temperature"])))
    logs = pick(all_logs[o][0], [r["first"], r["second"]])
    lines = {"goal": logs["goal_position"], "measured": logs["position"]}
    out["examples"] = {"output": o, **r, **{k: np.asarray(v)[:, ::4].round(4).tolist() for k, v in lines.items()}}
    save_models(jobs)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", choices=["check", "run", "summary"])
    ap.add_argument("--folder", type=Path, default=Path("friction_data"))
    a = ap.parse_args()
    if a.job == "run":
        run(a.folder)
    elif a.job == "check":
        check(a.folder)
    else:
        result = summary(a.folder)
        (RESULTS / "friction_learning.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
        print(json.dumps({k: result[k] for k in ("tests", "repeats", "motor")}, indent=1))
