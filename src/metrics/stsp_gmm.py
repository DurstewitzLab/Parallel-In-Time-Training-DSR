from typing import Optional, Union

from functools import partial
import jax
import jax.lax as lax
import jax.numpy as jnp
import jax.random as jr
from jax.scipy.special import logsumexp

from .registry import register


def compute_bandwidth_factor(shape: tuple[int, int], rule: str = "silverman") -> float:
    """
    Implements bandwidth estimation rules.
    See https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html#gaussian-kde for details.
    """
    if rule not in ["silverman", "scott"]:
        raise ValueError(
            f"Unknown rule: {rule}. Supported rules are 'silverman' and 'scott'."
        )

    n, d = shape

    if rule == "silverman":
        return float((n * (d + 2.0) / 4.0) ** (-1.0 / (d + 4.0)))
    return float(n ** (-1.0 / (d + 4.0)))


@jax.jit
def mahalanobis_distance(x: jax.Array, mu: jax.Array, diag_cov: jax.Array) -> jax.Array:
    """
    Computes Mahalanobis distance for each data point in `x` and all Gaussian with means `mu`
    and common diagonal covariance `diag_cov`.

    Args:
        x: Array of shape (n1, d)
        mu: Array of shape (n2, d)
        diag_cov: Array of shape (d,)

    Returns:
        Array of shape (n1, n2)
    """
    eps = jnp.finfo(diag_cov.dtype).eps
    inv_sqrt = jax.lax.rsqrt(diag_cov + eps)  # assumes diag_cov > 0
    x_scaled = x * inv_sqrt
    mu_scaled = mu * inv_sqrt
    x_sq = jnp.sum(x_scaled * x_scaled, axis=1, keepdims=True)
    mu_sq = jnp.sum(mu_scaled * mu_scaled, axis=1)[None, :]
    cross = x_scaled @ mu_scaled.T
    sq_dist = jnp.maximum(x_sq + mu_sq - 2.0 * cross, jnp.asarray(0.0, dtype=x.dtype))
    return 0.5 * sq_dist


@jax.jit
def log_sum_exp_mahalanobis_dists(
    samples: jax.Array, means: jax.Array, diag_cov: jax.Array
) -> jax.Array:
    """
    Computes log-sum-exp of Mahalanobis distances between `samples` and `means` for each sample.
    """
    dist = mahalanobis_distance(samples, means, diag_cov)
    return logsumexp(-dist, axis=1)


@partial(jax.jit, static_argnames=("batch_size",))
def exp_pairwise_kl_diag_cov(
    x: jax.Array, mu: jax.Array, diag_cov: jax.Array, batch_size: Optional[int] = None
) -> jax.Array:
    n1, d = x.shape
    n2 = mu.shape[0]

    if n1 * n2 * d < 1e9:
        return log_sum_exp_mahalanobis_dists(x, mu, diag_cov)
    if batch_size is None:
        # Keep each (batch, n2, d) block below the same size limit.
        batch_size = max(1, int(1e9 // (n2 * d)))

    result = jnp.zeros((n1,), dtype=x.dtype)
    for i in range(0, n1, batch_size):
        end_i = min(i + batch_size, n1)
        x_batch = x[i:end_i]
        result = result.at[i:end_i].set(
            log_sum_exp_mahalanobis_dists(x_batch, mu, diag_cov)
        )

    return result


@partial(jax.jit, static_argnames=("num_samples",))
def sample_gmm(
    means: jax.Array, diag_cov: jax.Array, num_samples: int, key: jax.Array
) -> jax.Array:
    """
    Samples from a GMM for the special case where all Gaussian components given by `means`
    have equal weight and common diagonal covariance `diag_cov`.
    """
    n_components, _ = means.shape
    key_indices, key_noise = jr.split(key)
    indices = jr.randint(
        key_indices, shape=(num_samples,), minval=0, maxval=n_components
    )
    selected_means = means[indices]
    noise = jr.normal(key_noise, shape=selected_means.shape, dtype=means.dtype)
    return selected_means + noise * jnp.sqrt(diag_cov)


@partial(jax.jit, static_argnames=("batch_size", "mc_num_samples"))
def d_kl_gmm_monte_carlo(
    X_true: jax.Array,
    X_gen: jax.Array,
    diag_cov: jax.Array,
    key: jax.Array,
    batch_size: Optional[int] = None,
    mc_num_samples: Optional[int] = 100_000,
) -> jax.Array:
    """
    Computes the Monte-Carlo approximation of the Kullback-Leibler divergence between two GMMs
    in the equal-weight, shared diagonal covariance case.
    """
    if batch_size is None:
        batch_size = mc_num_samples

    num_batches = (mc_num_samples + batch_size - 1) // batch_size
    batch_idx = jnp.arange(batch_size, dtype=jnp.int32)

    def body_fun(i: int, total: jax.Array) -> jax.Array:
        subkey = jr.fold_in(key, i)
        samples_true = sample_gmm(X_true, diag_cov, batch_size, subkey)

        log_p = log_sum_exp_mahalanobis_dists(samples_true, X_true, diag_cov)
        log_q = log_sum_exp_mahalanobis_dists(samples_true, X_gen, diag_cov)
        batch_delta = log_p - log_q

        remaining = mc_num_samples - i * batch_size
        valid_count = jnp.minimum(jnp.asarray(batch_size), remaining)
        valid_mask = (batch_idx < valid_count).astype(batch_delta.dtype)
        return total + jnp.sum(batch_delta * valid_mask)

    total = lax.fori_loop(0, num_batches, body_fun, jnp.zeros((), dtype=X_true.dtype))

    n1 = jnp.asarray(X_true.shape[0], dtype=X_true.dtype)
    n2 = jnp.asarray(X_gen.shape[0], dtype=X_true.dtype)
    return total / mc_num_samples - jnp.log(n1) + jnp.log(n2)


@partial(jax.jit, static_argnames=("batch_size",))
def d_kl_gmm_variational(
    X_true: jax.Array,
    X_gen: jax.Array,
    diag_cov: jax.Array,
    batch_size: Optional[int] = None,
) -> jax.Array:
    """
    Computes the variational approximation of the Kullback-Leibler divergence between two GMMs
    in the equal-weight, shared diagonal covariance case.
    """
    denominator = exp_pairwise_kl_diag_cov(X_true, X_gen, diag_cov, batch_size)
    numerator = exp_pairwise_kl_diag_cov(X_true, X_true, diag_cov, batch_size)

    n1 = jnp.asarray(X_true.shape[0], dtype=X_true.dtype)
    n2 = jnp.asarray(X_gen.shape[0], dtype=X_true.dtype)
    return jnp.mean(numerator - denominator - jnp.log(n1) + jnp.log(n2))


def delay_embed_time_series(x: jax.Array, m: int, tau: int) -> jax.Array:
    """
    Builds delay-coordinate vectors from a 2D time series with time on axis 0.
    """
    assert x.ndim == 2, f"x must be a 2D array but has shape {x.shape}"
    assert m >= 1, f"m must be at least 1 but is {m}"
    assert tau >= 1, f"tau must be at least 1 but is {tau}"

    num_vectors = x.shape[0] - (m - 1) * tau
    assert num_vectors > 0, (
        "time series is too short for delay embedding: "
        f"length={x.shape[0]}, m={m}, tau={tau}"
    )

    embedded = jnp.stack(
        [x[i * tau : i * tau + num_vectors] for i in range(m)], axis=1
    )
    return embedded.reshape(num_vectors, m * x.shape[1])


@register("state_space_divergence_gmm")
@partial(
    jax.jit,
    static_argnames=("cov_scaling", "method", "mc_num_samples", "batch_size"),
)
def state_space_divergence_gmm(
    X_true: jax.Array,
    X_gen: jax.Array,
    cov_scaling: Optional[Union[float, str]] = "silverman",
    method: Optional[str] = "variational",
    mc_num_samples: Optional[int] = 100_000,
    batch_size: Optional[int] = None,
    key: Optional[jax.Array] = None,
) -> jax.Array:
    """
    Compute the KL divergence between two equal-weight, shared-diagonal-covariance GMMs.

    `X_true` (data/ground truth) and `X_gen` (generated) are interpreted as component means.
    """
    assert X_true.ndim == X_gen.ndim == 2, (
        f"X_true and X_gen must be 2D arrays but have shapes {X_true.shape} and {X_gen.shape}"
    )

    _cov_scaling = 0.0
    if cov_scaling is None:
        _cov_scaling = compute_bandwidth_factor(X_true.shape, rule="silverman") ** 2
    elif isinstance(cov_scaling, str):
        if cov_scaling not in ("silverman", "scott"):
            raise ValueError(
                f"Unknown cov_scaling: {cov_scaling!r}. Use 'silverman', 'scott' "
                "or a positive float."
            )
        _cov_scaling = compute_bandwidth_factor(X_true.shape, rule=cov_scaling) ** 2
    else:
        assert cov_scaling > 0, f"cov_scaling must be positive but is {cov_scaling}"
        _cov_scaling = cov_scaling

    diag_sample_cov = jnp.var(X_true, axis=0, ddof=1)
    diag_cov = diag_sample_cov * _cov_scaling

    if method == "variational":
        return d_kl_gmm_variational(X_true, X_gen, diag_cov, batch_size)
    if method == "monte-carlo":
        if key is None:
            raise ValueError("`key` must be provided when method='monte-carlo'.")
        return d_kl_gmm_monte_carlo(
            X_true, X_gen, diag_cov, key, batch_size, mc_num_samples
        )

    raise ValueError(
        f"Unknown method: {method}. Supported methods are 'variational' and 'monte-carlo'."
    )


@register("state_space_divergence_gmm_with_delays")
@partial(
    jax.jit,
    static_argnames=(
        "cov_scaling",
        "method",
        "mc_num_samples",
        "batch_size",
        "m",
        "tau",
    ),
)
def state_space_divergence_gmm_with_delays(
    X_true: jax.Array,
    X_gen: jax.Array,
    m: int,
    tau: int,
    cov_scaling: Optional[Union[float, str]] = "silverman",
    method: Optional[str] = "variational",
    mc_num_samples: Optional[int] = 100_000,
    batch_size: Optional[int] = None,
    key: Optional[jax.Array] = None,
) -> jax.Array:
    """
    Delay-embed two time series and compute their GMM state-space divergence.
    """
    X_true_embedded = delay_embed_time_series(X_true, m=m, tau=tau)
    X_gen_embedded = delay_embed_time_series(X_gen, m=m, tau=tau)

    return state_space_divergence_gmm(
        X_true_embedded,
        X_gen_embedded,
        cov_scaling=cov_scaling,
        method=method,
        mc_num_samples=mc_num_samples,
        batch_size=batch_size,
        key=key,
    )
