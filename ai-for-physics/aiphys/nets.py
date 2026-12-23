"""Small neural networks written out in JAX, plus the two optimisers the experiments share."""
import jax
import jax.numpy as jnp
import optax


def init_mlp(key, sizes, dtype=jnp.float64):
    keys = jax.random.split(key, len(sizes) - 1)
    return [(jax.random.normal(k, (a, b), dtype) * jnp.sqrt(2.0 / (a + b)), jnp.zeros(b, dtype))
            for k, a, b in zip(keys, sizes[:-1], sizes[1:])]


def mlp(params, x):
    for w, b in params[:-1]:
        x = jnp.tanh(x @ w + b)
    w, b = params[-1]
    return x @ w + b


def count(params):
    return sum(p.size for p in jax.tree.leaves(params))


def adam(loss, params, steps, lr=1e-3, batches=None):
    """Adam with cosine decay. ``loss(params, batch)``; ``batches(i, key)`` draws a batch (None = full batch)."""
    opt = optax.adam(optax.cosine_decay_schedule(lr, steps, 0.01))

    def step(carry, i):
        p, s = carry
        batch = None if batches is None else batches(i, jax.random.fold_in(jax.random.PRNGKey(12), i))
        val, g = jax.value_and_grad(loss)(p, batch)
        up, s = opt.update(g, s, p)
        return (optax.apply_updates(p, up), s), val
    (params, _), hist = jax.jit(lambda c: jax.lax.scan(step, c, jnp.arange(steps)))((params, opt.init(params)))
    return params, hist


def lbfgs(loss, params, steps):
    """Full-batch L-BFGS with zoom line search."""
    opt = optax.lbfgs(memory_size=30)
    vg = optax.value_and_grad_from_state(loss)

    def step(carry, _):
        p, s = carry
        val, g = vg(p, state=s)
        up, s = opt.update(g, s, p, value=val, grad=g, value_fn=loss)
        return (optax.apply_updates(p, up), s), val
    (params, _), hist = jax.jit(lambda c: jax.lax.scan(step, c, None, length=steps))((params, opt.init(params)))
    return params, hist
