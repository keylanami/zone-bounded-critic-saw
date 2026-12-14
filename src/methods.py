"""
ZB-CRITIC-SAW - core methods.

Zone-bounded CRITIC-SAW with Entropy-SAW benchmarking for multi-criteria
minimum fare recommendation in online transportation.

Everything here is plain NumPy, deterministic, and documented, so every
number in the manuscript can be reproduced from ``data/data_v3.csv``.

Notation (rows = alternatives i = 1..n, columns = criteria j = 1..m)
-------------------------------------------------------------------
X : decision matrix (n x m), strictly positive
b : boolean vector (m); True = benefit criterion, False = cost criterion
Z : min-max normalised matrix (used by CRITIC)
R : linear SAW-normalised matrix (x/max for benefit, min/x for cost)
w : weight vector (m), sums to one
V : SAW preference score (n); a higher V allows a higher minimum fare

References
----------
CRITIC  : Diakoulaki, Mavrotas & Papayannakis (1995), Comput. Oper. Res. 22(7):763-770.
Entropy : Shannon (1948); Hwang & Yoon (1981), Multiple Attribute Decision Making.
SAW, TOPSIS : Hwang & Yoon (1981).
AHP     : Saaty (1990), Eur. J. Oper. Res. 48(1):9-26.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr

__version__ = "1.0.0"

# Random index of Saaty's consistency test (as printed in Table 1 of the paper-1 article)
RANDOM_INDEX = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


# ---------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------
def as_matrix(X) -> np.ndarray:
    """Return X as a float matrix (n x m)."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D matrix (alternatives x criteria).")
    return X


def as_polarity(b, m: int) -> np.ndarray:
    """Return b as a boolean vector of length m (True = benefit)."""
    b = np.asarray(b, dtype=bool).reshape(-1)
    if b.size != m:
        raise ValueError(f"Polarity vector has {b.size} entries but X has {m} criteria.")
    return b


def validate_matrix(X, b) -> None:
    """Raise ValueError when X cannot be processed by CRITIC/Entropy/SAW.

    Conditions: finite values, strictly positive values (needed by the min/x
    cost normalisation and by the entropy logarithm), at least three
    alternatives, and no constant criterion (a constant column has zero
    variance and an undefined correlation).
    """
    X = as_matrix(X)
    as_polarity(b, X.shape[1])
    if X.shape[0] < 3:
        raise ValueError("At least three alternatives are required.")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains missing or non-finite values (no imputation is performed).")
    if np.any(X <= 0):
        raise ValueError("All values must be strictly positive.")
    if np.any(np.isclose(X.max(axis=0), X.min(axis=0))):
        raise ValueError("At least one criterion is constant across alternatives.")


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
def minmax_normalize(X, b) -> np.ndarray:
    """Min-max normalisation used by CRITIC.

    benefit: z = (x - min) / (max - min);  cost: z = (max - x) / (max - min)
    """
    X = as_matrix(X)
    b = as_polarity(b, X.shape[1])
    mn, mx = X.min(axis=0), X.max(axis=0)
    rng = mx - mn
    return np.where(b, (X - mn) / rng, (mx - X) / rng)


def saw_normalize(X, b) -> np.ndarray:
    """Linear SAW normalisation.

    benefit: r = x / max;  cost: r = min / x
    """
    X = as_matrix(X)
    b = as_polarity(b, X.shape[1])
    return np.where(b, X / X.max(axis=0), X.min(axis=0) / X)


def vector_normalize(X, b=None, orient: bool = False) -> np.ndarray:
    """Vector normalisation x / ||x||.

    With ``orient=True`` a cost column is mirrored as 1 - x/||x|| so that a
    larger value is always better (used only in the normalisation-sensitivity
    test E8). TOPSIS uses the plain form (``orient=False``).
    """
    X = as_matrix(X)
    N = X / np.sqrt((X ** 2).sum(axis=0))
    if orient:
        b = as_polarity(b, X.shape[1])
        N = np.where(b, N, 1.0 - N)
    return N


# ---------------------------------------------------------------------------
# Objective weights
# ---------------------------------------------------------------------------
def critic_weights(X, b, normalization: str = "minmax", details: bool = False):
    """CRITIC weights (Diakoulaki et al., 1995).

    sigma_j = population standard deviation of the normalised column j
    rho_jk  = Pearson correlation between normalised columns j and k
    I_j     = sigma_j * sum_k (1 - rho_jk)
    w_j     = I_j / sum_l I_l

    normalization : "minmax" (original method), "saw" or "vector" (E8 variants)
    """
    X = as_matrix(X)
    b = as_polarity(b, X.shape[1])
    if normalization == "minmax":
        Z = minmax_normalize(X, b)
    elif normalization == "saw":
        Z = saw_normalize(X, b)
    elif normalization == "vector":
        Z = vector_normalize(X, b, orient=True)
    else:
        raise ValueError("normalization must be 'minmax', 'saw' or 'vector'.")
    sigma = Z.std(axis=0, ddof=0)
    corr = np.corrcoef(Z, rowvar=False)
    D = (1.0 - corr).sum(axis=0)
    info = sigma * D
    w = info / info.sum()
    if details:
        return w, {"Z": Z, "mean": Z.mean(axis=0), "sigma": sigma, "corr": corr, "D": D, "I": info}
    return w


def entropy_weights(X, b, basis: str = "saw", details: bool = False):
    """Shannon-entropy weights.

    p_ij = m_ij / sum_i m_ij,  e_j = -(1/ln n) sum_i p_ij ln p_ij,
    d_j = 1 - e_j,  w_j = d_j / sum_l d_l
    with the convention 0 * ln 0 = 0.

    basis : "saw"    -> m = SAW-normalised R (primary specification of this study)
            "raw"    -> m = X (direction-free entropy of the raw data; E8)
            "minmax" -> m = min-max Z (E8)
    """
    X = as_matrix(X)
    b = as_polarity(b, X.shape[1])
    if basis == "saw":
        M = saw_normalize(X, b)
    elif basis == "raw":
        M = X.copy()
    elif basis == "minmax":
        M = minmax_normalize(X, b)
    else:
        raise ValueError("basis must be 'saw', 'raw' or 'minmax'.")
    n = M.shape[0]
    P = M / M.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        plnp = np.where(P > 0, P * np.log(P), 0.0)
    h = -plnp / np.log(n)          # contribution of each alternative to e_j
    e = h.sum(axis=0)
    d = 1.0 - e
    w = d / d.sum()
    if details:
        return w, {"M": M, "P": P, "h": h, "e": e, "d": d}
    return w


def equal_weights(m: int) -> np.ndarray:
    """Equal weights 1/m (neutral baseline)."""
    return np.full(m, 1.0 / m)


def combined_weights(w1, w2) -> np.ndarray:
    """Multiplicative combination w_j = w1_j * w2_j / sum_l (w1_l * w2_l)."""
    p = np.asarray(w1, float) * np.asarray(w2, float)
    return p / p.sum()


WEIGHTING_METHODS = ("CRITIC", "Entropy", "Equal", "Combined")


def compute_weights(X, b, method: str) -> np.ndarray:
    """Weights for one of WEIGHTING_METHODS using the primary specification."""
    X = as_matrix(X)
    if method == "CRITIC":
        return critic_weights(X, b)
    if method == "Entropy":
        return entropy_weights(X, b)
    if method == "Equal":
        return equal_weights(X.shape[1])
    if method == "Combined":
        return combined_weights(critic_weights(X, b), entropy_weights(X, b))
    raise ValueError(f"Unknown weighting method: {method}")


# ---------------------------------------------------------------------------
# Aggregation and ranking
# ---------------------------------------------------------------------------
def saw_scores(X, b, w) -> np.ndarray:
    """SAW preference V_i = sum_j w_j r_ij."""
    return saw_normalize(X, b) @ np.asarray(w, float)


def topsis_scores(X, b, w) -> np.ndarray:
    """TOPSIS closeness coefficient with vector normalisation (Hwang & Yoon, 1981)."""
    X = as_matrix(X)
    b = as_polarity(b, X.shape[1])
    Vw = vector_normalize(X) * np.asarray(w, float)
    ideal = np.where(b, Vw.max(axis=0), Vw.min(axis=0))
    anti = np.where(b, Vw.min(axis=0), Vw.max(axis=0))
    d_plus = np.sqrt(((Vw - ideal) ** 2).sum(axis=1))
    d_minus = np.sqrt(((Vw - anti) ** 2).sum(axis=1))
    return d_minus / (d_plus + d_minus)


def rank_desc(v) -> np.ndarray:
    """Rank 1 = largest value; ties share the smallest rank."""
    return rankdata(-np.asarray(v, float), method="min").astype(int)


def run_pipeline(X, b, method: str) -> dict:
    """Weights, SAW scores and ranks for one weighting method."""
    w = compute_weights(X, b, method)
    V = saw_scores(X, b, w)
    return {"w": w, "V": V, "rank": rank_desc(V)}


# ---------------------------------------------------------------------------
# Rank agreement
# ---------------------------------------------------------------------------
def spearman(a, b) -> float:
    return float(spearmanr(a, b).statistic)


def kendall(a, b) -> float:
    return float(kendalltau(a, b).statistic)  # tau-b


def discordant_pairs(rank_a, rank_b) -> int:
    """Number of alternative pairs whose relative order differs (rank reversals)."""
    ra, rb = np.asarray(rank_a), np.asarray(rank_b)
    n = ra.size
    count = 0
    for i in range(n):
        for k in range(i + 1, n):
            if np.sign(ra[i] - ra[k]) != np.sign(rb[i] - rb[k]):
                count += 1
    return count


# ---------------------------------------------------------------------------
# Score-to-fare conversion
# ---------------------------------------------------------------------------
def fare_reference_scaling(V, ref_index: int, ref_fare: float) -> np.ndarray:
    """Protocol of the paper-1 article: T_i = T_ref * V_i / V_ref (one reference city for all zones)."""
    V = np.asarray(V, float)
    return ref_fare * V / V[ref_index]


def fare_zone_mean_scaling(V, zone_min) -> np.ndarray:
    """F1: T_i = zone_min_i * V_i / mean(V) (zone-aware, but not bounded by the zone ceiling)."""
    V = np.asarray(V, float)
    return np.asarray(zone_min, float) * V / V.mean()


def fare_zone_interpolation(V, zone_min, zone_max) -> np.ndarray:
    """F2 (proposed): T_i = zmin_i + (zmax_i - zmin_i) * (V_i - V_min) / (V_max - V_min).

    V_min and V_max are taken over all alternatives, so each city keeps its
    relative position while the fare stays inside its own regulatory band.
    """
    V = np.asarray(V, float)
    lo, hi = np.asarray(zone_min, float), np.asarray(zone_max, float)
    span = V.max() - V.min()
    if np.isclose(span, 0):
        return lo.copy()
    return lo + (hi - lo) * (V - V.min()) / span


def fare_absolute_interpolation(V, zone_min, zone_max) -> np.ndarray:
    """F3 (sensitivity variant): T_i = zmin_i + (zmax_i - zmin_i) * V_i, with V in [0, 1].

    Unlike F2, the lowest- and highest-scoring cities are not pinned to the
    zone floor and ceiling, and a city's fare does not depend on the scores of
    the other cities except through the weights and the normalisation.
    """
    V = np.clip(np.asarray(V, float), 0.0, 1.0)
    lo, hi = np.asarray(zone_min, float), np.asarray(zone_max, float)
    return lo + (hi - lo) * V


def within_bounds(T, zone_min, zone_max, tol: float = 0.5) -> np.ndarray:
    """True where zone_min <= T <= zone_max (tolerance in rupiah)."""
    T = np.asarray(T, float)
    return (T >= np.asarray(zone_min, float) - tol) & (T <= np.asarray(zone_max, float) + tol)


def round_fare(T, step: int = 10) -> np.ndarray:
    """Round fares to the nearest `step` rupiah (reporting only)."""
    return np.round(np.asarray(T, float) / step) * step


# ---------------------------------------------------------------------------
# AHP (only to reproduce the paper-1 article)
# ---------------------------------------------------------------------------
def ahp_weights(A, method: str = "approx") -> dict:
    """AHP priority vector and consistency ratio.

    method "approx": normalise columns, average rows (as in the paper-1 article)
    method "eigen" : principal right eigenvector
    """
    A = as_matrix(A)
    n = A.shape[0]
    if method == "approx":
        w = (A / A.sum(axis=0)).mean(axis=1)
        lam = float(np.mean((A @ w) / w))
    elif method == "eigen":
        vals, vecs = np.linalg.eig(A)
        k = int(np.argmax(vals.real))
        w = np.abs(vecs[:, k].real)
        w = w / w.sum()
        lam = float(vals[k].real)
    else:
        raise ValueError("method must be 'approx' or 'eigen'.")
    ci = (lam - n) / (n - 1)
    cr = ci / RANDOM_INDEX[n] if RANDOM_INDEX[n] > 0 else 0.0
    return {"w": w, "lambda_max": lam, "CI": ci, "CR": cr}


# ---------------------------------------------------------------------------
# Vectorised versions for Monte Carlo and bootstrap (stack of matrices)
# ---------------------------------------------------------------------------
def saw_normalize_batch(Xs, b) -> np.ndarray:
    """SAW normalisation for a stack Xs of shape (N, n, m)."""
    return np.where(b, Xs / Xs.max(axis=1, keepdims=True), Xs.min(axis=1, keepdims=True) / Xs)


def critic_weights_batch(Xs, b) -> np.ndarray:
    """CRITIC weights for a stack of matrices; returns (N, m)."""
    mn, mx = Xs.min(axis=1, keepdims=True), Xs.max(axis=1, keepdims=True)
    Z = np.where(b, (Xs - mn) / (mx - mn), (mx - Xs) / (mx - mn))
    n = Z.shape[1]
    sigma = Z.std(axis=1)
    Zc = (Z - Z.mean(axis=1, keepdims=True)) / sigma[:, None, :]
    corr = np.einsum("nij,nik->njk", Zc, Zc) / n
    D = (1.0 - corr).sum(axis=1)
    info = sigma * D
    return info / info.sum(axis=1, keepdims=True)


def entropy_weights_batch(Xs, b) -> np.ndarray:
    """Entropy weights (SAW basis) for a stack of matrices; returns (N, m)."""
    R = saw_normalize_batch(Xs, b)
    n = R.shape[1]
    P = R / R.sum(axis=1, keepdims=True)
    e = -(P * np.log(P)).sum(axis=1) / np.log(n)
    d = 1.0 - e
    return d / d.sum(axis=1, keepdims=True)


def weights_batch(Xs, b, method: str) -> np.ndarray:
    N, _, m = Xs.shape
    if method == "CRITIC":
        return critic_weights_batch(Xs, b)
    if method == "Entropy":
        return entropy_weights_batch(Xs, b)
    if method == "Equal":
        return np.full((N, m), 1.0 / m)
    if method == "Combined":
        p = critic_weights_batch(Xs, b) * entropy_weights_batch(Xs, b)
        return p / p.sum(axis=1, keepdims=True)
    raise ValueError(f"Unknown weighting method: {method}")


def ranks_batch(V) -> np.ndarray:
    """Ranks (1 = best) along axis 1 for a stack of score vectors (N, n)."""
    return (-V).argsort(axis=1, kind="stable").argsort(axis=1) + 1
