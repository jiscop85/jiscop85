"""Two-dimensional incompressible flow on a periodic square, vorticity form, Fourier pseudo-spectral.

    w_t + u . grad(w) = nu lap(w) - drag w + curl(f),    f = sin(4 y) in the x direction   (Kolmogorov flow)

Side 2 pi, nu = 1e-3, drag = 0.1. Linear terms are integrated exactly (integrating factor), the rest with RK4,
and products are dealiased with the 2/3 rule.
"""
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

NU, DRAG, KF = 1e-3, 0.1, 4


@lru_cache(None)
def operators(n):
    kx = np.fft.fftfreq(n, 1 / n)[:, None]
    ky = np.fft.rfftfreq(n, 1 / n)[None]
    k2 = kx ** 2 + ky ** 2
    inv = np.where(k2 > 0, 1 / np.where(k2 > 0, k2, 1), 0)
    keep = (np.abs(kx) < n / 3) & (ky < n / 3)
    y = np.arange(n) * 2 * np.pi / n
    force = np.fft.rfft2(np.broadcast_to(-KF * np.cos(KF * y), (n, n)))
    return kx, ky, k2, inv, keep, force


def steps_for(n, span, courant=1.6):
    """Fewest equal steps that cover ``span`` at a fixed Courant number. 1.6 / n is close to the stability limit
    of this flow (2.56 / n blows up), so every classical run is as cheap as it can be."""
    return int(np.ceil(span * n / courant - 1e-9))


def derivative(n, fd):
    """i k for each axis. With ``fd`` the exact derivative is replaced by the second-order central difference, whose
    effect on a Fourier mode is k -> sin(k dx) / dx: the same solver, but with the accuracy of a standard grid code."""
    kx, ky = operators(n)[:2]
    if fd:
        dx = 2 * np.pi / n
        kx, ky = np.sin(kx * dx) / dx, np.sin(ky * dx) / dx
    return 1j * kx, 1j * ky


def velocity(wh, n, fd=False):
    (dx, dy), inv = derivative(n, fd), operators(n)[3]
    psi = wh * inv
    return jnp.fft.irfft2(dy * psi, (n, n)), jnp.fft.irfft2(-dx * psi, (n, n))


def tendency(wh, n, leith=0.0, fd=False):
    """Advection, forcing and, if asked for, the Leith subgrid model nu_t = (leith * dx)^3 |grad w|."""
    (dx, dy), keep, force = derivative(n, fd), *operators(n)[4:]
    u, v = velocity(wh, n, fd)
    wx, wy = jnp.fft.irfft2(dx * wh, (n, n)), jnp.fft.irfft2(dy * wh, (n, n))
    out = force - jnp.fft.rfft2(u * wx + v * wy)
    if leith:
        nut = (leith * 2 * np.pi / n) ** 3 * jnp.sqrt(wx ** 2 + wy ** 2)
        out = out + dx * jnp.fft.rfft2(nut * wx) + dy * jnp.fft.rfft2(nut * wy)
    return (out * keep).astype(wh.dtype)


def step(wh, n, dt, leith=0.0, fd=False):
    _, _, k2, _, _, _ = operators(n)
    half = jnp.asarray(np.exp(-(NU * k2 + DRAG) * dt / 2), wh.real.dtype)
    a = tendency(wh, n, leith, fd)
    b = tendency(half * (wh + dt / 2 * a), n, leith, fd)
    c = tendency(half * wh + dt / 2 * b, n, leith, fd)
    d = tendency(half ** 2 * wh + dt * half * c, n, leith, fd)
    return half ** 2 * wh + dt / 6 * (half ** 2 * a + 2 * half * (b + c) + d)


def advance(wh, n, steps, dt, leith=0.0, fd=False):
    return jax.lax.scan(lambda w, _: (step(w, n, dt, leith, fd), None), wh, None, length=steps)[0]


def record(wh, n, frames, every, dt, leith=0.0, keep_n=None, fd=False):
    """Frames ``every`` steps apart, starting with the input, optionally truncated to a coarser grid."""
    def f(w, _):
        return advance(w, n, every, dt, leith, fd), resample(w, n, keep_n or n)
    return jax.lax.scan(f, wh, None, length=frames)


def resample(wh, n, m):
    """Move a spectrum between grids by truncating or zero-padding Fourier modes; coarse grids are dealiased."""
    if n == m:
        return wh
    h = min(n, m) // 2
    out = jnp.zeros((m, m // 2 + 1), wh.dtype)
    out = out.at[:h, :h].set(wh[:h, :h]).at[-h + 1:, :h].set(wh[-h + 1:, :h]) * (m / n) ** 2
    return out * operators(m)[4]


def random_flow(key, n):
    """Random smooth vorticity with energy around wavenumber 4 (start of the spin-up)."""
    _, _, k2, _, keep, _ = operators(n)
    k = np.sqrt(k2)
    noise = jnp.fft.rfft2(jax.random.normal(key, (n, n)))
    wh = noise * (k ** 2 * np.exp(-(k / 4.0) ** 2)) * keep
    w = jnp.fft.irfft2(wh, (n, n))
    return (wh * 4.0 / jnp.std(w)).astype(jnp.complex64)


def correlation(a, b, n):
    """Pearson correlation of two vorticity fields given by their spectra (zero mean)."""
    weight = np.ones(n // 2 + 1)
    weight[1:-1] = 2
    dot = jnp.sum((a * jnp.conj(b)).real * weight, (-2, -1))
    return dot / jnp.sqrt(jnp.sum(jnp.abs(a) ** 2 * weight, (-2, -1)) * jnp.sum(jnp.abs(b) ** 2 * weight, (-2, -1)))


def energy_spectrum(wh, n):
    """Kinetic energy per integer wavenumber shell."""
    kx, ky, k2, inv, _, _ = operators(n)
    weight = np.ones(n // 2 + 1)
    weight[1:-1] = 2
    e = 0.5 * np.abs(np.asarray(wh)) ** 2 * inv * weight / n ** 4
    shell = np.rint(np.sqrt(k2)).astype(int)
    return np.array([e[..., shell == s].sum(-1) for s in range(1, n // 3)]).T
