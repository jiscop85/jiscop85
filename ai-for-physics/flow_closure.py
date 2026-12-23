"""Learned correction for a coarse solver of two-dimensional turbulence, judged at equal computing cost.

A 32 x 32 or 64 x 64 grid cannot hold the small eddies, and after a while the coarse solver drifts away from the
truth. Here a small convolutional network adds a correction every 0.16 time units. It is trained through the solver
(backpropagation through up to 12 corrections and the solver steps between them), on flows computed at 256 x 256.

The question is not whether this beats the same coarse grid - it should - but whether it beats simply running the
classical solver on a finer grid with the same computing time.

    python flow_closure.py data  [--part 0/1]          high-resolution flows (long)
    python flow_closure.py train --grid 32             trains one network
    python flow_closure.py test                        accuracy and cost of everything, writes results/flow_closure.json
"""
import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from aiphys.flow2d import (
    advance,
    correlation,
    energy_spectrum,
    operators,
    random_flow,
    record,
    resample,
    steps_for,
    velocity,
)
from aiphys.nets import count
from aiphys.report import RESULTS

FINE, STORE, SPAN = 256, 64, 0.16                         # reference grid, stored grid, time between corrections
FRAMES, N_TRAIN, N_TEST = 151, 48, 16                     # 24 time units per flow
WIDTH = {32: 32, 64: 24}
STAGES = {32: [(2, 16, 1500, 2e-3), (12, 8, 1500, 1e-3)],   # corrections unrolled, batch, updates, learning rate
          64: [(2, 8, 1200, 2e-3), (10, 4, 1200, 1e-3)]}
SCALE = 4.8                                               # typical vorticity, used to normalise network inputs


# ------------------------------------------------------------------ data
def make_flow(seed):
    """Spin up to statistical equilibrium on 128 x 128, settle on 256 x 256, then record."""
    w = random_flow(jax.random.PRNGKey(seed), 128)
    w = advance(w, 128, 4000, 0.01)
    w = advance(resample(w, 128, FINE), FINE, 800, 0.005)
    return record(w, FINE, FRAMES, 32, 0.005, keep_n=STORE)[1], w


def data(folder, part):
    f = jax.jit(make_flow)
    for seed in range(N_TRAIN + N_TEST):
        out = folder / f"flow_{seed:03d}.npz"
        if (part is None or seed % 2 == part) and not out.exists():
            frames, start = f(1000 + seed)
            np.savez(out, frames=np.asarray(frames), start=np.asarray(start))
            print(out.name, flush=True)


def load(folder, seeds):
    return np.stack([np.load(folder / f"flow_{s:03d}.npz")["frames"] for s in seeds])


# ------------------------------------------------------------------ network
SHIFTS = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]


def init(key, width, layers):
    sizes = [3] + [width] * (layers - 1) + [2]
    ks = jax.random.split(key, layers)
    return [(jax.random.normal(k, (9 * a, b)) * jnp.sqrt(2.0 / (9 * a)) * (0.01 if i == layers - 1 else 1.0),
             jnp.zeros(b)) for i, (k, a, b) in enumerate(zip(ks, sizes[:-1], sizes[1:]))]


def conv3x3(h, w, b):
    """Periodic 3 x 3 convolution as nine shifted copies and one matrix product (fast on a CPU, also backwards)."""
    return jnp.concatenate([jnp.roll(h, s, (-3, -2)) for s in SHIFTS], -1) @ w + b


def conv3x3_fast(h, w, b):
    """The same operation through the native convolution: slower to train, faster for one flow at a time."""
    h = jnp.pad(h[None], ((0, 0), (1, 1), (1, 1), (0, 0)), mode="wrap")
    kernel = w.reshape(3, 3, -1, w.shape[-1])[::-1, ::-1]
    return jax.lax.conv_general_dilated(h, kernel, (1, 1), "VALID", dimension_numbers=("NHWC", "HWIO", "NHWC"))[0] + b


def correct(params, wh, n, conv=conv3x3):
    """Correction in flux form: the network returns a vorticity flux, its divergence is added to the flow, so the
    mean vorticity is untouched. ``wh`` may carry leading batch axes."""
    kx, ky, _, _, keep, _ = operators(n)
    u, v = velocity(wh, n)
    h = jnp.stack([jnp.fft.irfft2(wh, (n, n)) / SCALE, u, v], -1)
    for i, (w, b) in enumerate(params):
        g = conv(h, w, b)
        if i == len(params) - 1:
            break
        h = jax.nn.relu(g) + (h if h.shape == g.shape else 0)
    fx, fy = jnp.fft.rfft2(g[..., 0]), jnp.fft.rfft2(g[..., 1])
    return wh + (SPAN * (1j * kx * fx + 1j * ky * fy) * keep).astype(wh.dtype)


def hybrid_step(params, wh, n):
    k = steps_for(n, SPAN)
    return correct(params, advance(wh, n, k, SPAN / k), n)


def rollout(params, wh, n, frames):
    def f(w, _):
        w = hybrid_step(params, w, n)
        return w, w
    return jax.lax.scan(jax.checkpoint(f), wh, None, length=frames)[1]


# ------------------------------------------------------------------ training
def train(folder, n, width, layers, stages, seed=0, log=print):
    flows = jnp.asarray(jax.vmap(jax.vmap(lambda w: resample(w, STORE, n)))(load(folder, range(N_TRAIN))))
    params = init(jax.random.PRNGKey(seed), width, layers)
    weight = np.ones(n // 2 + 1)
    weight[1:-1] = 2
    norm = 1.0 / (n ** 4 * SCALE ** 2)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for horizon, batch, iters, lr in stages:
        opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(optax.cosine_decay_schedule(lr, iters, 0.05)))
        state = opt.init(params)

        def loss(p, start, target):
            pred = jnp.moveaxis(rollout(p, start, n, horizon), 0, 1)
            return jnp.mean(jnp.sum(jnp.abs(pred - target) ** 2 * weight, (-2, -1))) * norm

        @jax.jit
        def update(p, s, start, target):
            val, g = jax.value_and_grad(loss)(p, start, target)
            up, s = opt.update(g, s)
            return optax.apply_updates(p, up), s, val
        hist = []
        for i in range(iters):
            a, b = rng.integers(0, N_TRAIN, batch), rng.integers(0, FRAMES - horizon, batch)
            window = jnp.stack([flows[x, y:y + horizon + 1] for x, y in zip(a, b)])
            params, state, val = update(params, state, window[:, 0], window[:, 1:])
            hist.append(val)
            if (i + 1) % max(1, iters // 5) == 0:
                log(f"grid {n} horizon {horizon} iter {i + 1}: loss {np.mean(hist[-100:]):.3e}, "
                    f"{time.time() - t0:.0f} s", flush=True)
    return params, time.time() - t0


def save_net(n, params, seconds):
    np.savez_compressed(RESULTS / f"flow_net_{n}.npz", seconds=seconds,
                        **{f"{k}{i}": np.asarray(z) for i, layer in enumerate(params) for k, z in zip("wb", layer)})


def load_net(n):
    f = np.load(RESULTS / f"flow_net_{n}.npz")
    layers = range((len(f.files) - 1) // 2)
    return [(jnp.asarray(f[f"w{i}"]), jnp.asarray(f[f"b{i}"])) for i in layers], float(f["seconds"])


# ------------------------------------------------------------------ evaluation
def crossing(corr, level=0.9):
    """Time at which each correlation curve first falls below ``level`` (linear interpolation)."""
    out = []
    for c in np.asarray(corr):
        i = int(np.argmax(c < level)) if (c < level).any() else len(c) - 1
        out.append(SPAN * (i - 1 + (c[i - 1] - level) / max(c[i - 1] - c[i], 1e-9)) if i else 0.0)
    return np.array(out)


def costs(jobs, rounds=25):
    """Milliseconds per unit of flow time for one flow. Methods take turns, so that a slow moment of the machine hits
    all of them; the median over rounds is kept. Run pinned to one core."""
    jobs = {k: (jax.jit(f), w) for k, (f, w) in jobs.items()}
    for f, w in jobs.values():
        jax.block_until_ready(f(f(w)))
    times = {k: [] for k in jobs}
    for _ in range(rounds):
        for k, (f, w) in jobs.items():
            t = time.perf_counter()
            for _ in range(12):
                w = f(w)
            jax.block_until_ready(w)
            times[k].append((time.perf_counter() - t) / (12 * SPAN) * 1e3)
    return {k: float(np.median(v)) for k, v in times.items()}


def compare(ref, pred, n, common=32):
    """Correlation on the modes that every method resolves, so that all are judged on the same thing."""
    cut = jax.vmap(jax.vmap(lambda w: resample(w, n, common)))
    return correlation(jax.vmap(jax.vmap(lambda w: resample(w, STORE, common)))(ref), cut(pred), common)


def classical(n, start, leith=0.0, fd=False):
    k = steps_for(n, SPAN)
    run = jax.jit(jax.vmap(lambda w: record(resample(w, FINE, n), n, FRAMES, k, SPAN / k, leith,
                                          min(n, STORE), fd)[1]))
    return run(start)


def judge(methods):
    """What the classical solvers need for the same accuracy: grid size, and computing time for the spectral one."""
    def curve(kind, key):
        return np.array(sorted((m["valid_time"], m[key]) for m in methods if m["kind"] == kind)).T
    base = {m["grid"]: m["ms_per_unit"] for m in methods if m["kind"] == "classical"}
    t, ms = curve("classical", "ms_per_unit")
    for m in methods:
        if m["kind"] in ("leith", "learned"):
            m["spectral_grid_matched"] = float(np.interp(m["valid_time"], *curve("classical", "grid")))
            m["second_order_grid_matched"] = float(np.interp(m["valid_time"], *curve("second order", "grid"), left=0))
            m["spectral_ms_matched"] = float(np.exp(np.interp(m["valid_time"], t, np.log(ms))))
            m["speedup"] = m["spectral_ms_matched"] / m["ms_per_unit"]
            m["speedup_if_correction_were_free"] = m["spectral_ms_matched"] / base[m["grid"]]


def test(folder):
    flows = [np.load(folder / f"flow_{s:03d}.npz") for s in range(N_TRAIN, N_TRAIN + N_TEST)]
    ref, start = jnp.stack([f["frames"] for f in flows]), jnp.stack([f["start"] for f in flows])
    out = {"test_flows": N_TEST, "span": SPAN, "frames": FRAMES, "methods": []}
    show, jobs = {}, {}

    def add(name, kind, n, pred, step, extra=None):
        m = min(n, STORE)
        corr = compare(ref, pred, m)
        t = crossing(corr)
        if step is not None:
            jobs[name] = (step, resample(start[0], FINE, n))
        row = {"name": name, "kind": kind, "grid": n, "valid_time": float(t.mean()),
               "standard_error": float(t.std(ddof=1) / np.sqrt(len(t))),
               "correlation": np.asarray(corr.mean(0)).round(4).tolist(), **(extra or {})}
        out["methods"].append(row)
        print({k: v for k, v in row.items() if k != "correlation"}, flush=True)
        return t

    # Leith subgrid model: the strongest simple classical fix, coefficient chosen on training flows
    tr = [np.load(folder / f"flow_{s:03d}.npz") for s in range(8)]
    tr_ref = jnp.stack([f["frames"][:80] for f in tr])
    tr_w = jax.vmap(lambda w: resample(w, STORE, STORE))(tr_ref[:, 0])
    times = {}
    for n in (32, 64):
        k = steps_for(n, SPAN)
        best = (-1, 0)
        for c in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
            p = jax.jit(jax.vmap(lambda w: record(resample(w, STORE, n), n, 80, k, SPAN / k, c)[1]))(tr_w)
            best = max(best, (float(crossing(compare(tr_ref, p, n)).mean()), c))
        c = best[1]
        times[f"leith{n}"] = add(f"Leith {n}", "leith", n, classical(n, start, c),
                                 lambda w, n=n, k=k, c=c: advance(w, n, k, SPAN / k, c), {"coefficient": c})
    for n in (32, 40, 48, 64, 80, 96, 128):
        k = steps_for(n, SPAN)
        pred = classical(n, start)
        times[f"classical{n}"] = add(f"Classical {n}", "classical", n, pred,
                                     lambda w, n=n, k=k: advance(w, n, k, SPAN / k))
        show[f"classical{n}"] = pred if n in (32, 64) else None
    for n in (32, 64):
        (net, seconds), k = load_net(n), steps_for(n, SPAN)
        s0 = jax.vmap(lambda w: resample(w, FINE, n))(start)
        pred = jnp.moveaxis(jax.jit(lambda w: rollout(net, w, n, FRAMES - 1))(s0), 0, 1)
        pred = jnp.concatenate([s0[:, None], pred], 1)
        times[f"learned{n}"] = add(f"Learned {n}", "learned", n, pred,
                                   lambda w, n=n, k=k, net=net: correct(net, advance(w, n, k, SPAN / k), n,
                                                                        conv3x3_fast),
                                   {"parameters": count(net), "train_seconds": seconds})
        show[f"learned{n}"] = pred
    for n in (64, 96, 128, 192, 256):                    # accuracy only: a real stencil code has other costs
        times[f"second_order{n}"] = add(f"Second order {n}", "second order", n, classical(n, start, fd=True), None)
    ms = costs(jobs)
    for m in out["methods"]:
        if m["name"] in ms:
            m["ms_per_unit"] = ms[m["name"]]
    judge(out["methods"])
    out["spectra"] = {"reference": energy_spectrum(ref[:, 75:], STORE).mean((0, 1)).tolist(), **{
        k: energy_spectrum(v[:, 75:], v.shape[-2]).mean((0, 1)).tolist() for k, v in show.items() if v is not None}}
    out["per_flow_valid_time"] = {k: v.round(3).tolist() for k, v in times.items()}
    print(json.dumps([{k: v for k, v in m.items() if k != "correlation"} for m in out["methods"]], indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["data", "train", "test"])
    ap.add_argument("--folder", type=Path, default=Path("flow_data"))
    ap.add_argument("--part", type=int)
    ap.add_argument("--grid", type=int, default=32)
    a = ap.parse_args()
    a.folder.mkdir(exist_ok=True)
    if a.job == "data":
        data(a.folder, a.part)
    elif a.job == "train":
        net, seconds = train(a.folder, a.grid, WIDTH[a.grid], 5, STAGES[a.grid])
        save_net(a.grid, net, seconds)
    else:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "flow_closure.json").write_text(json.dumps(test(a.folder), separators=(",", ":")) + "\n")
