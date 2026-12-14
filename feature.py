import numpy as np
from tqdm import tqdm

# ============================================================
# Feature construction
# ============================================================
def valid_positions(n: int, order: int) -> np.ndarray:
    """0-indexed positions corresponding to I_d={i: d<i<n-d} in 1-indexing."""
    pos = np.arange(order, n - order - 1, dtype=np.int64)
    if pos.size < 2:
        raise ValueError(
            f"Need at least two valid positions, but got N_d={pos.size}. "
            f"Increase n or decrease order."
        )
    return pos

def build_pair_index_arrays(
    n: int,
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return row-aligned raw positions and local endpoint indices."""
    pos = valid_positions(n, order)
    i, j = np.triu_indices(pos.size, k=1)
    local_pairs = np.column_stack((i, j)).astype(np.int64, copy=False)
    raw_pairs = pos[local_pairs]
    return pos, raw_pairs, local_pairs

def precompute_trig(raw: np.ndarray, dtype=np.float32) -> np.ndarray:
    """
    Precompute cosine/sine once for all observations.

    trig[t, i, 0] = cos(raw[t, i])
    trig[t, i, 1] = sin(raw[t, i])
    """
    raw = np.asarray(raw)
    trig = np.empty((raw.shape[0], raw.shape[1], 2), dtype=dtype)
    trig[..., 0] = np.cos(raw)
    trig[..., 1] = np.sin(raw)
    return trig

def torus_pair_feature_from_trig(
    trig_now: np.ndarray,
    trig_lag: np.ndarray,
) -> np.ndarray:
    """
    Vectorized torus-pair feature with the original feature order:
        for i in range(dim):
            for j in range(dim):
                cc, cs, sc, ss
    """
    
    return (
        trig_now[:, None, :, None]
        * trig_lag[None, :, None, :]
    ).reshape(-1)

def swap_delta_torus_from_trig(
    trig: np.ndarray,
    p: int,
    q: int,
    order: int,
) -> np.ndarray:
    """Compute h(original) - h(swapped) using precomputed trig values."""
    n, dim_local, _ = trig.shape
    per_lag = 4 * dim_local * dim_local
    delta = np.zeros(order * per_lag, dtype=trig.dtype)

    def after_value(idx: int) -> np.ndarray:
        if idx == p:
            return trig[q]
        if idx == q:
            return trig[p]
        return trig[idx]

    for lag in range(1, order + 1):
        candidates = (p, q, p + lag, q + lag)
        affected = []
        for t in candidates:
            if lag <= t < n and t not in affected:
                affected.append(t)

        before = np.zeros(per_lag, dtype=trig.dtype)
        after = np.zeros(per_lag, dtype=trig.dtype)

        for t in affected:
            before += torus_pair_feature_from_trig(trig[t], trig[t - lag])
            after += torus_pair_feature_from_trig(
                after_value(t),
                after_value(t - lag),
            )

        start = (lag - 1) * per_lag
        delta[start:start + per_lag] = before - after

    return delta

def build_X_torus(
    raw,
    order,
    dtype=np.float32,
    show_progress: bool = True,
):
    """Build X_ij = h(original) - h(swapped)."""
    raw = np.asarray(raw)
    n, dim_local = raw.shape
    _, raw_pairs, _ = build_pair_index_arrays(n, order)

    trig = precompute_trig(raw, dtype=dtype)

    n_pairs = raw_pairs.shape[0]
    n_features = order * 4 * dim_local * dim_local
    X = np.empty((n_pairs, n_features), dtype=dtype)

    iterator = enumerate(raw_pairs)
    if show_progress:
        iterator = tqdm(iterator, total=n_pairs)

    for row, (p, q) in iterator:
        X[row] = swap_delta_torus_from_trig(
            trig,
            int(p),
            int(q),
            order,
        )

    return X


def build_time_reversal_delta_h_order1(
    raw,
    dtype=np.float64,
):
    """
    Construct

        delta_h[t]
        = h(x_t, x_{t-1}) - h(x_{t-1}, x_t)

    for a first-order Markov model.
    """
    raw = np.asarray(raw)

    if raw.ndim != 2:
        raise ValueError("raw must have shape (n_time, dim).")

    if raw.shape[0] < 2:
        raise ValueError("Need at least two time points.")

    trig = precompute_trig(raw, dtype=dtype)
    trig_minus = precompute_trig(-raw, dtype=dtype)


    n = raw.shape[0]
    dim = raw.shape[1]

    n_features = 4 * dim * dim
    delta_h = np.empty(
        (n - 1, n_features),
        dtype=dtype,
    )

    for t in range(1, n):
        h_forward = torus_pair_feature_from_trig(
            trig[t],
            trig[t - 1],
        )

        h_reverse = torus_pair_feature_from_trig(
            trig_minus[t - 1],
            trig_minus[t],
        )

        delta_h[t - 1] = h_forward - h_reverse

    ###もし19x19の対角に相当する部分を無効化したいのであれば以下を利用する。
    # for i in range(19):
    #     delta_h[:, 4 * (19 * i + i) : 4 * (19 * i + i) + 4] = 0

    return delta_h


def calc_epr(
    theta,
    raw,
    dtype=np.float64,
    return_contributions=False,
):
    """
    Empirical EPR estimator for a stationary
    first-order Markov model.

    EPR =
        E[
          theta^T {
            h(X_t, X_{t-1})
            - h(X_{t-1}, X_t)
          }
        ].

    The stationary one-point potential terms have
    zero expectation.
    """
    theta = np.asarray(
        theta,
        dtype=np.float64,
    ).reshape(-1)

    delta_h = build_time_reversal_delta_h_order1(
        raw,
        dtype=dtype,
    )

    if theta.size != delta_h.shape[1]:
        raise ValueError(
            f"theta has {theta.size} parameters, "
            f"but h has {delta_h.shape[1]} features."
        )

    contributions = delta_h @ theta

    epr = float(contributions.mean())

    if return_contributions:
        return epr, contributions

    return epr