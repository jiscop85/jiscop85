"""Viscous Burgers equation u_t + u u_x = nu u_xx: exact solution and classical solvers."""
import jax
import jax.numpy as jnp
import numpy as np

NU = 0.01 / np.pi


def exact(x, t, nu=NU, nodes=100):
    """Cole-Hopf solution on [-1, 1] for u(x, 0) = -sin(pi x), u(+-1, t) = 0 (Gauss-Hermite quadrature)."""
    x, t = np.broadcast_arrays(np.asarray(x, float), np.asarray(t, float))
    z, w = np.polynomial.hermite.hermgauss(nodes)
    y = x[..., None] - 2 * np.sqrt(nu * np.maximum(t, 1e-14))[..., None] * z
    e = -np.cos(np.pi * y) / (2 * np.pi * nu)
    f = w * np.exp(e - e.max(-1, keepdims=True))          # shifted exponent: no overflow at small nu
    return -(np.sin(np.pi * y) * f).sum(-1) / f.sum(-1)


def finite_volume(nu=NU, n=1024, t_end=1.0, cfl=0.4, save=101, nu_max=None):
    """Second-order central scheme in conservation form with RK4 in time. Returns x, t, u[t, x].
    ``nu_max`` fixes the time step, so that ``nu`` itself may be traced or differentiated."""
    dx = 2.0 / n
    x = jnp.linspace(-1, 1, n + 1)
    dt0 = min(cfl * dx, 0.25 * dx ** 2 / (nu_max or nu) * 1.4)
    sub = int(np.ceil(t_end / (save - 1) / dt0))
    dt = t_end / (save - 1) / sub

    def rhs(u):
        um = 0.5 * (u[1:] + u[:-1])
        flux = 0.5 * um ** 2 - nu * (u[1:] - u[:-1]) / dx
        return jnp.zeros_like(u).at[1:-1].set(-(flux[1:] - flux[:-1]) / dx)

    def step(u, _):
        k1 = rhs(u)
        k2 = rhs(u + dt / 2 * k1)
        k3 = rhs(u + dt / 2 * k2)
        k4 = rhs(u + dt * k3)
        return u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), None

    def frame(u, _):
        return jax.lax.scan(step, u, None, length=sub)[0], u
    u0 = -jnp.sin(jnp.pi * x)
    last, hist = jax.lax.scan(frame, u0, None, length=save - 1)
    return x, jnp.linspace(0, t_end, save), jnp.concatenate([hist, last[None]])


def spectral_periodic(u0, nu, t_end=1.0, steps=2000):
    """Fourier pseudo-spectral solver on the periodic unit interval (integrating factor, RK4, 2/3 dealiasing)."""
    n = u0.shape[-1]
    k = 2 * jnp.pi * jnp.fft.rfftfreq(n, 1.0 / n)
    keep = k <= k.max() * 2 / 3
    dt = t_end / steps
    half = jnp.exp(-nu * k ** 2 * dt / 2)

    def nl(v):
        u = jnp.fft.irfft(v * keep, n)
        return -0.5j * k * jnp.fft.rfft(u * u) * keep

    def step(v, _):
        a = nl(v)
        b = nl(half * (v + dt / 2 * a))
        c = nl(half * v + dt / 2 * b)
        d = nl(half ** 2 * v + dt * half * c)
        return half ** 2 * v + dt / 6 * (half ** 2 * a + 2 * half * (b + c) + d), None
    v, _ = jax.lax.scan(step, jnp.fft.rfft(u0), None, length=steps)
    return jnp.fft.irfft(v, n)
