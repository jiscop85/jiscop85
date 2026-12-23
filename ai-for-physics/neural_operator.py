"""Fourier neural operator: learn the solution map of the Burgers equation, u(x, 0) -> u(x, 1), for any start.

Unlike a PINN, which solves one problem, an operator network is trained on many solved examples and then answers new
ones in a single pass. Trained on a 64-point grid, it is tested on unseen starts at 64 to 512 points without
retraining, and compared with a convolutional network of similar size and with the spectral solver that made the data.

Periodic domain [0, 1], nu = 0.01, starts drawn from a Gaussian random field.

    python neural_operator.py [--quick]
"""
import jax
import jax.numpy as jnp
import numpy as np

from aiphys.burgers import spectral_periodic
from aiphys.nets import adam, count
from aiphys.report import args, save, timed

NU, FINE, TRAIN_GRID = 0.01, 512, 64
WIDTH, MODES, LAYERS = 32, 16, 4


def random_starts(key, n):
    """Smooth zero-mean random fields: Fourier modes 1-12 with decaying amplitude, scaled to unit RMS on average."""
    k = jnp.arange(1, 13)
    amp = 1.0 / (1 + (k / 3.0) ** 2)
    amp = amp / jnp.sqrt(jnp.sum(amp ** 2))
    a, b = jax.random.normal(key, (2, n, 12))
    x = jnp.arange(FINE) / FINE
    ph = 2 * jnp.pi * k[:, None] * x
    return (a * amp) @ jnp.cos(ph) + (b * amp) @ jnp.sin(ph)


def make_data(key, n):
    u0 = random_starts(key, n)
    solve = jax.jit(jax.vmap(lambda u: spectral_periodic(u, NU, steps=2000)))
    return u0, jnp.concatenate([solve(c) for c in jnp.split(u0, max(1, n // 100))])


def dense(key, a, b):
    return jax.random.normal(key, (a, b)) * jnp.sqrt(1.0 / a), jnp.zeros(b)


def init(key, kind):
    ks = jax.random.split(key, 2 * LAYERS + 3)
    p = {"lift": dense(ks[0], 2, WIDTH), "p1": dense(ks[1], WIDTH, 64), "p2": dense(ks[2], 64, 1), "blocks": []}
    for i in range(LAYERS):
        if kind == "fno":
            r = jax.random.normal(ks[3 + 2 * i], (2, MODES, WIDTH, WIDTH)) / WIDTH
        else:                                            # kernel 33: the same number of weights as the FNO layer
            r = jax.random.normal(ks[3 + 2 * i], (2 * MODES + 1, WIDTH, WIDTH)) / np.sqrt(33 * WIDTH)
        p["blocks"].append((r, dense(ks[4 + 2 * i], WIDTH, WIDTH)))
    return p


def apply(p, u, kind):
    """u: (batch, points) -> (batch, points)."""
    n = u.shape[-1]
    x = jnp.broadcast_to(jnp.arange(n) / n, u.shape)
    h = jnp.stack([u, x], -1) @ p["lift"][0] + p["lift"][1]
    for i, (r, (w, b)) in enumerate(p["blocks"]):
        if kind == "fno":
            f = jnp.fft.rfft(h, axis=1)[:, :MODES]
            f = jnp.einsum("bkc,kcd->bkd", f, r[0] + 1j * r[1])
            g = jnp.fft.irfft(f, n, axis=1)
        else:                                            # periodic convolution with a 33-point kernel, done by FFT
            taps = jnp.zeros((n, WIDTH, WIDTH)).at[jnp.arange(-MODES, MODES + 1) % n].set(r)
            f = jnp.einsum("bkc,kcd->bkd", jnp.fft.rfft(h, axis=1), jnp.fft.rfft(taps, axis=0))
            g = jnp.fft.irfft(f, n, axis=1)
        h = g + h @ w + b
        h = jax.nn.gelu(h) if i < LAYERS - 1 else h
    h = jax.nn.gelu(h @ p["p1"][0] + p["p1"][1])
    return (h @ p["p2"][0] + p["p2"][1])[..., 0]


def rel_error(pred, ref):
    return jnp.linalg.norm(pred - ref, axis=-1) / jnp.linalg.norm(ref, axis=-1)


if __name__ == "__main__":
    a = args()
    n_train, n_test, steps = (100, 100, 60) if a.quick else (1000, 200, 10000)
    ktr, kte, kinit = jax.random.split(jax.random.PRNGKey(0), 3)
    (u0, u1), t_data = timed(lambda: make_data(ktr, n_train))
    v0, v1 = make_data(kte, n_test)
    v_ref = jax.jit(jax.vmap(lambda u: spectral_periodic(u, NU, steps=4000)))(v0[:50])
    s = FINE // TRAIN_GRID
    xtr, ytr = u0[:, ::s], u1[:, ::s]
    out = {"nu": NU, "train_examples": n_train, "test_examples": n_test, "train_grid": TRAIN_GRID,
           "solver_step_halving_difference": float(rel_error(v1[:50], v_ref).max()), "models": {}}
    print("data", t_data, "s; solver self-check", out["solver_step_halving_difference"], flush=True)
    for kind in ("fno", "cnn"):
        def loss(p, batch):
            xb, yb = batch
            return jnp.mean(rel_error(apply(p, xb, kind), yb))

        def batches(i, key):
            j = jax.random.randint(key, (20,), 0, n_train)
            shift = jax.random.randint(jax.random.fold_in(key, 1), (), 0, TRAIN_GRID)
            return jnp.roll(xtr[j], shift, 1), jnp.roll(ytr[j], shift, 1)      # the equation is shift invariant
        params = init(kinit, kind)
        (params, hist), sec = timed(lambda: adam(loss, params, steps, 1e-3, batches))
        errs = {}
        for g in (64, 128, 256, 512):
            q = FINE // g
            errs[g] = float(rel_error(jax.jit(lambda z: apply(params, z, kind))(v0[:, ::q]), v1[:, ::q]).mean())
        out["models"][kind] = {"parameters": count(params), "train_seconds": sec,
                               "train_loss": float(hist[-200:].mean()), "relative_error_by_grid": errs}
        print(kind, out["models"][kind], flush=True)
        if kind == "fno":
            f = jax.jit(lambda z: apply(params, z, "fno"))
            coarse, ref = v0[:, ::4], v1[:, ::4]
            pred = jax.block_until_ready(f(coarse))                            # compile first, then time
            tf = float(np.median([timed(lambda: f(coarse))[1] for _ in range(20)]))
            err_f = float(rel_error(pred, ref).mean())
            for n_steps in (10, 20, 30, 40, 60, 80, 120, 160, 250):            # cheapest solver run at least as good
                solve = jax.jit(jax.vmap(lambda u: spectral_periodic(u, NU, steps=n_steps)))
                err_s = float(rel_error(jax.block_until_ready(solve(coarse)), ref).mean())
                if err_s <= err_f:
                    break
            ts = float(np.median([timed(lambda: solve(coarse))[1] for _ in range(20)]))
            out["speed"] = {"batch": n_test, "grid": 128, "fno_ms": 1000 * tf, "fno_error": err_f,
                            "solver_ms": 1000 * ts, "solver_error": err_s, "solver_steps": n_steps}
            e = np.asarray(rel_error(f(v0), v1))
            i = np.argsort(e)[[len(e) // 2, int(len(e) * .9)]]
            out["examples"] = [{"error": float(e[j]), "start": np.asarray(v0[j, ::4]).round(4).tolist(),
                                "exact": np.asarray(v1[j, ::4]).round(4).tolist(),
                                "fno": np.asarray(f(v0[j:j + 1])[0, ::4]).round(4).tolist()} for j in map(int, i)]
            print(out["speed"], flush=True)
    save("neural_operator", out, a)
