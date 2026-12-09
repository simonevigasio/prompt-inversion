"""Stage A diagnostics: why a solve fails. Uses the truth, so it is never part of recover().

Three different reasons can make Stage A miss the prompt code:

* the optimizer: it stops before a minimum (ill conditioning, too few iterations);
* the landscape: it stops at a genuine local minimum far from the truth;
* identifiability: the observation is reproduced (residual at the float32 floor) by codes
  different from the true ones, so no optimizer can single out the truth.

The tools below separate them:

``block_scales``      mean squared Jacobian column norm per coordinate block, at a point.
                      A large prompt/noise imbalance makes λI-damped LM neglect the weak block.
``stationarity``      ||Jᵀr|| / (σ_max(J) ||r||) in [0, 1]: 0 at a stationary point.
``min_curvature``     k-step Lanczos on the full Hessian of 0.5||r||²; a clearly negative
                      smallest Ritz value proves a descent direction (not a local minimum).
``block_spectrum``    singular values of J restricted to one coordinate block (the others
                      fixed), from its Gram matrix built with one JVP + one VJP per column.
                      Being a Gram matrix in float32, values below ~1e-3 σ_max are not reliable.
``endpoint_report``   residual, code errors, and both checks at a solver end point.

The Lanczos and power iterations run matrix-free (JVP / VJP / forward-over-reverse).
"""
import jax
import jax.numpy as jnp
import numpy as np


def residual_function(forward, observation):
    y = jnp.asarray(observation, dtype=jnp.float32)

    def residual(x):
        return (forward(x) - y).reshape(-1)

    return residual


def block_scales(residual, x, blocks: dict, probes=8, seed=0):
    """{block: mean over the block's coordinates of ||J e_i||²}, by Rademacher probes:
    E||J z||² = ||J_block||_F² for z uniform on {-1, 1} in the block and 0 elsewhere."""
    key = jax.random.PRNGKey(seed)
    jvp = jax.jit(lambda v: jax.jvp(residual, (x,), (v,))[1])
    out = {}
    for b, (name, (start, stop)) in enumerate(blocks.items()):
        total = 0.0
        for i in range(probes):
            z = jax.random.rademacher(jax.random.fold_in(key, b * probes + i), (stop - start,),
                                      dtype=jnp.float32)
            v = jnp.zeros_like(x).at[start:stop].set(z)
            total += float(jnp.sum(jvp(v) ** 2))
        out[name] = total / probes / (stop - start)
    return out


def block_spectrum(residual, x, start, stop, chunk=64):
    """Singular values (descending) of J[:, start:stop] at x, from J_bᵀ J_b."""
    _, vjp = jax.vjp(residual, x)

    def column(e):
        return vjp(jax.jvp(residual, (x,), (e,))[1])[0][start:stop]

    columns = jax.jit(jax.vmap(column))
    n = stop - start
    gram = np.zeros((n, n))
    for a in range(0, n, chunk):
        idx = np.arange(a, min(a + chunk, n))
        e = jnp.zeros((len(idx), x.size), dtype=x.dtype).at[np.arange(len(idx)), start + idx].set(1.0)
        gram[:, idx] = np.asarray(columns(e), dtype=np.float64).T
    eig = np.linalg.eigvalsh((gram + gram.T) / 2)[::-1]
    return np.sqrt(np.clip(eig, 0.0, None))


def stationarity(residual, x, power_iterations=20, seed=0):
    """(s, σ_max(J)) with s = ||Jᵀr|| / (σ_max(J) ||r||); σ_max by power iteration on JᵀJ."""
    r, vjp = jax.vjp(residual, x)
    jvp = jax.jit(lambda v: jax.jvp(residual, (x,), (v,))[1])
    jt = jax.jit(lambda w: vjp(w)[0])
    g = jt(r)
    v = jax.random.normal(jax.random.PRNGKey(seed), x.shape, dtype=x.dtype)
    v = v / jnp.linalg.norm(v)
    s2 = 0.0
    for _ in range(power_iterations):
        w = jt(jvp(v))
        s2 = float(jnp.linalg.norm(w))
        v = w / max(s2, 1e-30)
    smax = np.sqrt(s2)
    rn = float(jnp.linalg.norm(r))
    return float(jnp.linalg.norm(g)) / max(smax * rn, 1e-30), smax


def min_curvature(residual, x, steps=20, seed=0):
    """(smallest, largest) Ritz value of the Hessian of 0.5||r||² at x, k-step Lanczos with
    full reorthogonalization. Ritz values lie inside the spectrum: a clearly negative smallest
    one proves a descent direction; a nonnegative one supports (does not prove) a minimum."""
    grad = jax.grad(lambda z: 0.5 * jnp.sum(residual(z) ** 2))
    hvp = jax.jit(lambda v: jax.jvp(grad, (x,), (v,))[1])
    q = np.asarray(jax.random.normal(jax.random.PRNGKey(seed), x.shape), dtype=np.float64)
    Q = [q / np.linalg.norm(q)]
    alphas, betas = [], []
    for j in range(steps):
        w = np.asarray(hvp(jnp.asarray(Q[-1], dtype=x.dtype)), dtype=np.float64)
        alphas.append(float(w @ Q[-1]))
        for _ in range(2):
            for qi in Q:
                w = w - (w @ qi) * qi
        b = float(np.linalg.norm(w))
        if j == steps - 1 or b < 1e-12:
            break
        betas.append(b)
        Q.append(w / b)
    T = np.diag(alphas) + np.diag(betas[:len(alphas) - 1], 1) + np.diag(betas[:len(alphas) - 1], -1)
    ritz = np.linalg.eigvalsh(T)
    return float(ritz[0]), float(ritz[-1])


def endpoint_report(forward, residual, x, truth, observation_norm, *, lanczos_steps=20, seed=0):
    """Everything about one end point: relative residual, relative code errors against the
    truth (prompt and noise codes), stationarity, and the Hessian's smallest/largest Ritz values."""
    p, g = forward.codes(x)
    rel = lambda a, b: float(np.linalg.norm(np.asarray(a) - b) / max(np.linalg.norm(b), 1e-30))   # noqa: E731
    s, smax = stationarity(residual, x, seed=seed)
    lo, hi = min_curvature(residual, x, steps=lanczos_steps, seed=seed)
    return {"relative_residual": float(jnp.linalg.norm(residual(x))) / observation_norm,
            "prompt_code_relative_error": rel(p, truth["prompt_code"]),
            "noise_code_relative_error": rel(g, truth["noise_code"]),
            "stationarity": s, "sigma_max": smax, "hessian_min": lo, "hessian_max": hi,
            "hessian_min_relative": lo / max(abs(hi), 1e-30)}
