"""Distance reach of the injected search, d_L,95% (Sec. III B, Figs. 6-7).

Two definitions, chosen with ``distance_reach(..., method=...)``:

``"efficiency"`` (default since v1.3)
    For each chirp mass the recovered fraction is computed at each injected
    distance, eff_i = k_i / n_i. A non-increasing curve is fitted to these
    points (weighted isotonic regression, weights n_i: the detection probability
    cannot grow with distance, so noisy inversions are pooled). d_L,95% is the
    distance where that curve crosses 95%, linearly interpolated in log d between
    the last point >= 95% and the next one. It follows the points where at least
    95% of the injections are recovered and does not depend on how many injections
    sit at smaller distances.

    Uncertainty (1-sigma Wilson bounds, z = 1, ~68%, as before), using that the
    efficiency cannot grow with distance:
      * lower bound of the efficiency at d_j: every distance d_m >= d_j has an
        efficiency <= eff(d_j), so eff(d_j) >= the pooled fraction over
        [d_j, d_J] for any d_J >= d_j; L_j = max over J of the Wilson lower
        bound of sum(k) / sum(n) over d_j..d_J (pooling only outwards, so the
        injections at smaller distances never enter);
      * upper bound: symmetrically, eff(d_j) <= the pooled fraction over
        [d_I, d_j] for any d_I <= d_j; U_j = min over I of the Wilson upper bound.
    d95_low (d95_high) is where L (U) crosses 95%, with the same log-d
    interpolation; they are clipped to the injected range and bracket d95.
    A single point with n injections, all recovered, has L = n / (n + 1): it
    needs n >= 19 to be certified >= 95% on its own; with fewer injections per
    point the certification comes from pooling the following points.
    ``censored`` flags masses whose fitted curve is >= 95% at the largest
    distance (d95 is then only a lower limit).

``"cumulative"`` (paper v1.0)
    The injections are ordered by distance and the cumulative recovered fraction
    (recovered / injected up to distance d) is computed. The distance reach is the
    largest distance before that fraction first drops below 95%. The 1-sigma
    uncertainty uses the Wilson score interval of the cumulative fraction: applying
    the same rule to its lower (upper) bound gives the lower (upper) bound of the
    reach. This value depends on the injection grid (more saturated points at small
    distance push it outwards), so it is kept only to reproduce the paper.
"""

import numpy as np
import pandas as pd

RECOVERY_FRACTION = 0.95
WILSON_Z = 1.0  # ~68% interval


def wilson_interval(k, n, z=WILSON_Z):
    """Wilson score interval of a binomial proportion k/n."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    phat = k / n
    denom = 1 + z ** 2 / n
    center = (phat + z ** 2 / (2 * n)) / denom
    halfwidth = (z / denom) * np.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2))
    return center - halfwidth, center + halfwidth


def first_crossing(distances, fraction, threshold=RECOVERY_FRACTION):
    """Largest distance such that ``fraction >= threshold`` at every distance up to it.

    Returns None if the fraction is already below threshold at the closest distance.
    """
    below = np.flatnonzero(np.asarray(fraction) < threshold)
    if below.size == 0:
        return distances[-1]
    if below[0] == 0:
        return None
    return distances[below[0] - 1]


def isotonic_decreasing(values, weights):
    """Weighted least-squares non-increasing fit (pool-adjacent-violators)."""
    blocks = []  # [mean, weight, size]
    for v, w in zip(np.asarray(values, float), np.asarray(weights, float)):
        blocks.append([v, w, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            v2, w2, s2 = blocks.pop()
            v1, w1, s1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, s1 + s2])
    return np.concatenate([np.full(s, v) for v, _, s in blocks])


def efficiency_crossing(distances, efficiency, threshold=RECOVERY_FRACTION):
    """Distance where a non-increasing efficiency curve crosses ``threshold`` (log-d interpolation).

    Returns (distance, status): status is "ok", "above" (>= threshold everywhere: the
    largest distance is returned) or "below" (< threshold already at the closest:
    the smallest distance is returned).
    """
    d, e = np.asarray(distances, float), np.asarray(efficiency, float)
    below = np.flatnonzero(e < threshold)
    if below.size == 0:
        return d[-1], "above"
    i = below[0]
    if i == 0:
        return d[0], "below"
    f = (e[i - 1] - threshold) / (e[i - 1] - e[i])
    return 10 ** (np.log10(d[i - 1]) + f * (np.log10(d[i]) - np.log10(d[i - 1]))), "ok"


def efficiency_points(distance, recovered):
    """Per-distance (d, k, n) table, sorted by distance."""
    grp = (pd.DataFrame({"distance": distance, "recovered": np.asarray(recovered, dtype=bool)})
           .groupby("distance")["recovered"].agg(k="sum", n="count").reset_index())
    return grp.sort_values("distance").reset_index(drop=True)


def monotone_bounds(k, n, z=WILSON_Z):
    """Per-distance Wilson bounds of a non-increasing efficiency (pooled outwards / inwards)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    m = len(k)
    lower, upper = np.empty(m), np.empty(m)
    for j in range(m):
        lo_out, _ = wilson_interval(np.cumsum(k[j:]), np.cumsum(n[j:]), z)       # pools [j, J]
        _, hi_in = wilson_interval(np.cumsum(k[j::-1]), np.cumsum(n[j::-1]), z)  # pools [I, j]
        lower[j], upper[j] = lo_out.max(), hi_in.min()
    return lower, upper


def efficiency_reach(distance, recovered, threshold=RECOVERY_FRACTION, z=WILSON_Z):
    """d95 of one chirp mass from the per-distance efficiency (see module docstring).

    Returns a dict (d95, d95_low, d95_high, censored, n_distances) or None when the
    fitted efficiency is already below ``threshold`` at the closest distance.
    """
    pts = efficiency_points(distance, recovered)
    d, k, n = pts["distance"].to_numpy(float), pts["k"].to_numpy(float), pts["n"].to_numpy(float)
    fit = isotonic_decreasing(k / n, n)
    d95, status = efficiency_crossing(d, fit, threshold)
    if status == "below":
        return None
    lower, upper = monotone_bounds(k, n, z)
    lo = efficiency_crossing(d, lower, threshold)[0]
    hi = efficiency_crossing(d, upper, threshold)[0]
    return {"d95": d95, "d95_low": min(lo, d95), "d95_high": max(hi, d95),
            "censored": status == "above", "n_distances": len(d)}


def distance_reach(mchirp, distance, recovered, threshold=RECOVERY_FRACTION, z=WILSON_Z,
                   method="efficiency"):
    """d_L,95% per chirp mass with its 68% bounds.

    Inputs are per-injection arrays. Returns a DataFrame with columns
    ``mchirp``, ``d95``, ``d95_low``, ``d95_high`` (same units as ``distance``)
    and, for ``method="efficiency"``, ``censored``; chirp masses that never reach
    the threshold are omitted. ``method="cumulative"`` gives the paper v1.0 values.
    """
    if method not in ("efficiency", "cumulative"):
        raise ValueError(f"unknown method {method!r}")
    df = pd.DataFrame({"mchirp": mchirp, "distance": distance, "recovered": np.asarray(recovered, dtype=bool)})
    rows = []
    for mc in sorted(df["mchirp"].unique()):
        sub = df[df["mchirp"] == mc]
        if method == "efficiency":
            r = efficiency_reach(sub["distance"], sub["recovered"], threshold, z)
            if r is not None:
                rows.append({"mchirp": mc, **r})
            continue
        grp = (sub.groupby("distance")["recovered"]
               .agg(detected="sum", total="count").reset_index().sort_values("distance"))
        d = grp["distance"].to_numpy()
        k_cum = grp["detected"].cumsum().to_numpy()
        n_cum = grp["total"].cumsum().to_numpy()
        frac_low, frac_high = wilson_interval(k_cum, n_cum, z)

        d95 = first_crossing(d, k_cum / n_cum, threshold)
        if d95 is None:
            continue
        upper = first_crossing(d, frac_high, threshold)  # optimistic fraction -> larger distance
        lower = first_crossing(d, frac_low, threshold)   # pessimistic fraction -> smaller distance
        rows.append({
            "mchirp": mc,
            "d95": d95,
            "d95_low": d[0] if lower is None else lower,
            "d95_high": d95 if upper is None else upper,
        })
    return pd.DataFrame(rows)


def pchip_curve(x, y, n=400):
    """Shape-preserving interpolation through (x, y) in log-log space."""
    from scipy.interpolate import PchipInterpolator

    log_x, log_y = np.log10(x), np.log10(y)
    order = np.argsort(log_x)
    interpolator = PchipInterpolator(log_x[order], log_y[order])
    x_dense = np.logspace(log_x.min(), log_x.max(), n)
    return x_dense, 10 ** interpolator(np.log10(x_dense))
