"""Exact pure-NumPy/SciPy Group Sequential Design engine matching R `gsDesign`.

Implements:
- Spending functions: `sfLDOF`, `sfLDPocock`, `sfHSD`, `sfPower`
- Fixed boundary families: `OF` (Delta=0), `Pocock` (Delta=0.5), `WT` (Wang-Tsiatis Delta)
- Jennison-Turnbull (2000) Simpson r-grid recursive numerical integration (`gs_prob`)
- Sequential boundary & inflation solver (`gs_design`) for test types 1, 2, 3, and 4
- Fixed-design sample size / event helpers: `n_normal`, `n_binomial` (Difference/RR/OR),
  `n_events` (Schoenfeld), `n_survival` (Lachin-Foulkes unif/expo), `n_surv` & `gs_surv`
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy import optimize, stats

EXTREME_Z = 20.0


# ---------------------------------------------------------------------------
# Spending functions (cumulative spend f(t) in [0, total] for t in [0, 1])
# ---------------------------------------------------------------------------


def spend_value(family: str, total: float, t: float, param: float | None = None) -> float:
    """Evaluate a cumulative alpha/beta spending function at information fraction `t`."""
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return float(total)
    if total <= 0.0:
        return 0.0

    if family == "sfLDOF":
        z = float(stats.norm.isf(total / 2.0))
        return float(min(total, max(0.0, 2.0 * stats.norm.sf(z / math.sqrt(t)))))

    if family == "sfLDPocock":
        return float(min(total, max(0.0, total * math.log(1.0 + (math.e - 1.0) * t))))

    if family == "sfHSD":
        gamma = -4.0 if param is None else float(param)
        if abs(gamma) < 1e-8:
            return float(total * t)
        num = 1.0 - math.exp(-gamma * t)
        den = 1.0 - math.exp(-gamma)
        return float(min(total, max(0.0, total * (num / den))))

    if family == "sfPower":
        rho = 2.0 if param is None else float(param)
        if rho <= 0.0:
            raise ValueError("Kim-DeMets power spending parameter must be positive.")
        return float(min(total, max(0.0, total * (t ** rho))))

    raise ValueError(f"Unknown spending function: {family}")


def spending_increments(family: str, total: float, timing: Sequence[float], param: float | None = None) -> np.ndarray:
    cum = np.array([spend_value(family, total, float(t), param) for t in timing], dtype=np.float64)
    cum[-1] = float(total)
    inc = np.diff(np.concatenate([[0.0], cum]))
    return np.maximum(inc, 0.0)


# ---------------------------------------------------------------------------
# Jennison-Turnbull (2000) Simpson r-grid quadrature matching `gsDesign::gsProbability`
# ---------------------------------------------------------------------------


def jt_grid(r: int, mu: float, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Build Jennison & Turnbull (2000, Ch. 19) Simpson quadrature knots & weights on `[lo, hi]`."""
    r = max(int(r), 4)
    k_idx = np.arange(1, 6 * r, dtype=np.float64)
    z = np.empty_like(k_idx)
    m1 = k_idx <= r
    m2 = (k_idx > r) & (k_idx <= 5 * r)
    m3 = k_idx > 5 * r
    z[m1] = -3.0 - 4.0 * np.log(r / k_idx[m1])
    z[m2] = -3.0 + 3.0 * (k_idx[m2] - r) / (2.0 * r)
    z[m3] = 3.0 + 4.0 * np.log(r / (6.0 * r - k_idx[m3]))
    z = z + mu

    interior = z[(z > lo) & (z < hi)]
    pts = np.concatenate([[lo], interior, [hi]])
    mids = 0.5 * (pts[:-1] + pts[1:])
    full = np.empty(2 * len(pts) - 1, dtype=np.float64)
    full[0::2] = pts
    full[1::2] = mids

    h = np.diff(pts)
    w = np.zeros(len(full), dtype=np.float64)
    w[0::2][:-1] += h / 6.0
    w[0::2][1:] += h / 6.0
    w[1::2] = 4.0 * h / 6.0
    return full, w


def _step_probs_and_grid(
    prev_x: np.ndarray,
    prev_h: np.ndarray,
    i_prev: float,
    i_curr: float,
    theta: float,
    a_j: float,
    b_j: float,
    r: int,
    *,
    need_next_grid: bool = True,
) -> tuple[float, float, np.ndarray | None, np.ndarray | None]:
    """Propagate continuation density from stage j-1 to stage j."""
    di = i_curr - i_prev
    s_curr = math.sqrt(i_curr)
    s_prev = math.sqrt(i_prev)
    s_di = math.sqrt(di)
    inv_s_di = 1.0 / s_di
    cond_mean_prev = (s_prev * prev_x + theta * di) / s_curr
    cond_sd = s_di / s_curr

    p_up = float(np.sum(prev_h * stats.norm.sf((b_j - cond_mean_prev) / cond_sd)))
    p_lo = float(np.sum(prev_h * stats.norm.cdf((a_j - cond_mean_prev) / cond_sd))) if a_j > -EXTREME_Z + 0.5 else 0.0

    if not need_next_grid:
        return p_lo, p_up, None, None
    if a_j >= b_j:
        return p_lo, p_up, np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    mu_j = theta * s_curr
    lo_c = max(a_j, mu_j - 12.0)
    hi_c = min(b_j, mu_j + 12.0)
    if lo_c >= hi_c:
        return p_lo, p_up, np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    x_next, w_next = jt_grid(r, mu_j, lo_c, hi_c)
    # Transition density f(x_next | prev_x) = (s_curr / s_di) * phi((s_curr * x_next - s_prev * prev_x - theta * di) / s_di)
    arg = (s_curr * x_next[:, None] - s_prev * prev_x[None, :] - theta * di) * inv_s_di
    dens = (s_curr * inv_s_di) * stats.norm.pdf(arg) @ prev_h
    h_next = w_next * dens
    return p_lo, p_up, x_next, h_next


def gs_prob(
    a: Sequence[float],
    b: Sequence[float],
    n_i: Sequence[float],
    theta: float,
    r: int = 18,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute stagewise `(lower_prob, upper_prob)` for boundaries `(a, b)` at information `n_i`."""
    k = len(n_i)
    lo_probs = np.zeros(k, dtype=np.float64)
    up_probs = np.zeros(k, dtype=np.float64)

    i0 = float(n_i[0])
    mu0 = theta * math.sqrt(i0)
    a0 = float(a[0])
    b0 = float(b[0])
    up_probs[0] = float(stats.norm.sf(b0 - mu0))
    lo_probs[0] = float(stats.norm.cdf(a0 - mu0)) if a0 > -EXTREME_Z + 0.5 else 0.0

    if k == 1 or a0 >= b0:
        return lo_probs, up_probs

    lo_c = max(a0, mu0 - 12.0)
    hi_c = min(b0, mu0 + 12.0)
    if lo_c >= hi_c:
        return lo_probs, up_probs

    prev_x, w0 = jt_grid(r, mu0, lo_c, hi_c)
    prev_h = w0 * stats.norm.pdf(prev_x - mu0)

    for j in range(1, k):
        if len(prev_x) == 0:
            break
        p_lo, p_up, next_x, next_h = _step_probs_and_grid(
            prev_x,
            prev_h,
            float(n_i[j - 1]),
            float(n_i[j]),
            theta,
            float(a[j]),
            float(b[j]),
            r,
            need_next_grid=(j < k - 1),
        )
        lo_probs[j] = p_lo
        up_probs[j] = p_up
        if next_x is not None and next_h is not None:
            prev_x, prev_h = next_x, next_h

    return lo_probs, up_probs


def _solve_upper_bound_at_stage(
    prev_x: np.ndarray | None,
    prev_h: np.ndarray | None,
    i_prev: float,
    i_curr: float,
    theta: float,
    target_prob: float,
) -> float:
    """Solve `b_j` such that stagewise upper crossing probability equals `target_prob`."""
    if target_prob <= 1e-15:
        return EXTREME_Z
    if prev_x is None or prev_h is None:
        mu = theta * math.sqrt(i_curr)
        if target_prob >= 1.0 - 1e-15:
            return -EXTREME_Z
        return float(mu + stats.norm.isf(target_prob))

    if len(prev_x) == 0:
        return EXTREME_Z

    di = i_curr - i_prev
    s_curr = math.sqrt(i_curr)
    s_prev = math.sqrt(i_prev)
    cond_mean = (s_prev * prev_x + theta * di) / s_curr
    cond_sd = math.sqrt(di) / s_curr
    max_mass = float(np.sum(prev_h))
    if target_prob >= max_mass - 1e-15:
        return -EXTREME_Z

    def fn(b_val: float) -> float:
        return float(np.sum(prev_h * stats.norm.sf((b_val - cond_mean) / cond_sd))) - target_prob

    lo, hi = -EXTREME_Z, EXTREME_Z
    if fn(hi) >= 0.0:
        return hi
    if fn(lo) <= 0.0:
        return lo
    return float(optimize.brentq(fn, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=200))


def _solve_lower_bound_at_stage(
    prev_x: np.ndarray | None,
    prev_h: np.ndarray | None,
    i_prev: float,
    i_curr: float,
    theta: float,
    target_prob: float,
) -> float:
    """Solve `a_j` such that stagewise lower crossing probability equals `target_prob`."""
    if target_prob <= 1e-15:
        return -EXTREME_Z
    if prev_x is None or prev_h is None:
        mu = theta * math.sqrt(i_curr)
        if target_prob >= 1.0 - 1e-15:
            return EXTREME_Z
        return float(mu + stats.norm.ppf(target_prob))

    if len(prev_x) == 0:
        return EXTREME_Z

    di = i_curr - i_prev
    s_curr = math.sqrt(i_curr)
    s_prev = math.sqrt(i_prev)
    cond_mean = (s_prev * prev_x + theta * di) / s_curr
    cond_sd = math.sqrt(di) / s_curr
    max_mass = float(np.sum(prev_h))
    if target_prob >= max_mass - 1e-15:
        return EXTREME_Z

    def fn(a_val: float) -> float:
        return float(np.sum(prev_h * stats.norm.cdf((a_val - cond_mean) / cond_sd))) - target_prob

    lo, hi = -EXTREME_Z, EXTREME_Z
    if fn(lo) >= 0.0:
        return lo
    if fn(hi) <= 0.0:
        return hi
    return float(optimize.brentq(fn, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=200))


def _solve_upper_spending_only(
    timing: np.ndarray,
    alpha_inc: np.ndarray,
    r: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve upper boundaries `b` with no lower bound (`a = -EXTREME_Z`) under theta=0."""
    k = len(timing)
    b = np.empty(k, dtype=np.float64)
    up_prob = np.empty(k, dtype=np.float64)
    prev_x: np.ndarray | None = None
    prev_h: np.ndarray | None = None

    for j in range(k):
        i_prev = float(timing[j - 1]) if j > 0 else 0.0
        i_curr = float(timing[j])
        b[j] = _solve_upper_bound_at_stage(prev_x, prev_h, i_prev, i_curr, 0.0, float(alpha_inc[j]))
        if j == 0:
            up_prob[0] = float(stats.norm.sf(b[0]))
            if k > 1:
                lo_c = -12.0
                hi_c = min(b[0], 12.0)
                if lo_c < hi_c:
                    prev_x, w0 = jt_grid(r, 0.0, lo_c, hi_c)
                    prev_h = w0 * stats.norm.pdf(prev_x)
                else:
                    prev_x = np.array([], dtype=np.float64)
                    prev_h = np.array([], dtype=np.float64)
        else:
            assert prev_x is not None and prev_h is not None
            _, p_up, next_x, next_h = _step_probs_and_grid(
                prev_x,
                prev_h,
                i_prev,
                i_curr,
                0.0,
                -EXTREME_Z,
                b[j],
                r,
                need_next_grid=(j < k - 1),
            )
            up_prob[j] = p_up
            prev_x, prev_h = next_x, next_h

    return b, up_prob


def _solve_symmetric_spending(
    timing: np.ndarray,
    alpha_inc: np.ndarray,
    r: int,
) -> np.ndarray:
    """Solve symmetric boundaries `b` (with `a = -b`) under theta=0 matching upper-tail spend `alpha_inc`."""
    k = len(timing)
    b = np.empty(k, dtype=np.float64)
    prev_x: np.ndarray | None = None
    prev_h: np.ndarray | None = None

    for j in range(k):
        i_prev = float(timing[j - 1]) if j > 0 else 0.0
        i_curr = float(timing[j])
        b[j] = max(0.0, _solve_upper_bound_at_stage(prev_x, prev_h, i_prev, i_curr, 0.0, float(alpha_inc[j])))
        if j == 0:
            if k > 1:
                lo_c = max(-b[0], -12.0)
                hi_c = min(b[0], 12.0)
                if lo_c < hi_c:
                    prev_x, w0 = jt_grid(r, 0.0, lo_c, hi_c)
                    prev_h = w0 * stats.norm.pdf(prev_x)
                else:
                    prev_x = np.array([], dtype=np.float64)
                    prev_h = np.array([], dtype=np.float64)
        else:
            assert prev_x is not None and prev_h is not None
            _, _, next_x, next_h = _step_probs_and_grid(
                prev_x,
                prev_h,
                i_prev,
                i_curr,
                0.0,
                -b[j],
                b[j],
                r,
                need_next_grid=(j < k - 1),
            )
            prev_x, prev_h = next_x, next_h

    return b


def _solve_fixed_family_boundaries(
    timing: np.ndarray,
    alpha: float,
    delta_wt: float,
    symmetric: bool,
    r: int,
) -> np.ndarray:
    """Solve Wang-Tsiatis / OBF (delta=0) / Pocock (delta=0.5) scalar constant C with `b_j = C * t_j^(delta - 0.5)`."""
    weights = np.power(timing, delta_wt - 0.5)

    def err(c: float) -> float:
        b = c * weights
        a = -b if symmetric else np.full_like(b, -EXTREME_Z)
        _, up = gs_prob(a, b, timing, 0.0, r=r)
        return float(np.sum(up)) - alpha

    lo, hi = 0.05, 10.0
    while err(lo) < 0.0 and lo > 1e-4:
        lo *= 0.5
    while err(hi) > 0.0 and hi < 30.0:
        hi *= 1.5
    c_root = float(optimize.brentq(err, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=200))
    return c_root * weights


def _solve_lower_given_upper_and_delta(
    timing: np.ndarray,
    b: np.ndarray,
    beta_inc: np.ndarray,
    delta_seq: float,
    r: int,
) -> tuple[np.ndarray, float]:
    """Given fixed upper bounds `b` and drift `delta_seq`, solve interim `a[0..k-2]` and return `a_k - b_k`."""
    k = len(timing)
    a = np.empty(k, dtype=np.float64)
    prev_x: np.ndarray | None = None
    prev_h: np.ndarray | None = None

    for j in range(k):
        i_prev = float(timing[j - 1]) if j > 0 else 0.0
        i_curr = float(timing[j])
        if j < k - 1:
            a_j = _solve_lower_bound_at_stage(prev_x, prev_h, i_prev, i_curr, delta_seq, float(beta_inc[j]))
            if a_j >= float(b[j]):
                a[j:] = b[j:]
                return a, float(2.0 * EXTREME_Z)
            a[j] = a_j
            if j == 0:
                mu0 = delta_seq * math.sqrt(i_curr)
                lo_c = max(a[0], mu0 - 12.0)
                hi_c = min(b[0], mu0 + 12.0)
                if lo_c < hi_c:
                    prev_x, w0 = jt_grid(r, mu0, lo_c, hi_c)
                    prev_h = w0 * stats.norm.pdf(prev_x - mu0)
                else:
                    prev_x = np.array([], dtype=np.float64)
                    prev_h = np.array([], dtype=np.float64)
            else:
                assert prev_x is not None and prev_h is not None
                _, _, next_x, next_h = _step_probs_and_grid(
                    prev_x,
                    prev_h,
                    i_prev,
                    i_curr,
                    delta_seq,
                    a[j],
                    b[j],
                    r,
                    need_next_grid=True,
                )
                prev_x, prev_h = next_x, next_h
        else:
            a_k = _solve_lower_bound_at_stage(prev_x, prev_h, i_prev, i_curr, delta_seq, float(beta_inc[j]))
            a[j] = float(b[j])
            return a, float(a_k - b[j])

    return a, 0.0


def _solve_binding_given_delta(
    timing: np.ndarray,
    alpha_inc: np.ndarray,
    beta_inc: np.ndarray,
    delta_seq: float,
    r: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """For `test.type=3` (binding futility), march H0 and H1 grids jointly and return `(a, b, a_k - b_k)`."""
    k = len(timing)
    a = np.empty(k, dtype=np.float64)
    b = np.empty(k, dtype=np.float64)

    x0: np.ndarray | None = None
    h0: np.ndarray | None = None
    x1: np.ndarray | None = None
    h1: np.ndarray | None = None

    for j in range(k):
        i_prev = float(timing[j - 1]) if j > 0 else 0.0
        i_curr = float(timing[j])
        b[j] = _solve_upper_bound_at_stage(x0, h0, i_prev, i_curr, 0.0, float(alpha_inc[j]))
        a_j = _solve_lower_bound_at_stage(x1, h1, i_prev, i_curr, delta_seq, float(beta_inc[j]))
        if j < k - 1:
            if a_j >= float(b[j]) or b[j] <= -EXTREME_Z + 0.5:
                a[j:] = b[j]
                b[j + 1 :] = b[j]
                return a, b, float(2.0 * EXTREME_Z)
            a[j] = a_j
            if j == 0:
                lo0, hi0 = max(a[0], -12.0), min(b[0], 12.0)
                if lo0 < hi0:
                    x0, w0 = jt_grid(r, 0.0, lo0, hi0)
                    h0 = w0 * stats.norm.pdf(x0)
                else:
                    x0, h0 = np.array([], dtype=np.float64), np.array([], dtype=np.float64)

                mu1 = delta_seq * math.sqrt(i_curr)
                lo1, hi1 = max(a[0], mu1 - 12.0), min(b[0], mu1 + 12.0)
                if lo1 < hi1:
                    x1, w1 = jt_grid(r, mu1, lo1, hi1)
                    h1 = w1 * stats.norm.pdf(x1 - mu1)
                else:
                    x1, h1 = np.array([], dtype=np.float64), np.array([], dtype=np.float64)
            else:
                assert x0 is not None and h0 is not None and x1 is not None and h1 is not None
                _, _, x0, h0 = _step_probs_and_grid(x0, h0, i_prev, i_curr, 0.0, a[j], b[j], r, need_next_grid=True)
                _, _, x1, h1 = _step_probs_and_grid(x1, h1, i_prev, i_curr, delta_seq, a[j], b[j], r, need_next_grid=True)
        else:
            if b[j] <= -EXTREME_Z + 0.5:
                a[j] = float(b[j])
                return a, b, float(2.0 * EXTREME_Z)
            a[j] = float(b[j])
            return a, b, float(a_j - b[j])

    return a, b, 0.0


def _expected_n(
    n_i: np.ndarray,
    lower_prob: np.ndarray | None,
    upper_prob: np.ndarray,
) -> float:
    k = len(n_i)
    stop = upper_prob.copy()
    if lower_prob is not None:
        stop = stop + lower_prob
    if k == 1:
        return float(n_i[0])
    # Terminal probability at final look absorbs any remaining continuation mass
    en = float(np.sum(n_i[:-1] * stop[:-1]) + n_i[-1] * max(0.0, 1.0 - float(np.sum(stop[:-1]))))
    return en


def gs_design(
    *,
    k: int = 3,
    test_type: int = 4,
    alpha: float = 0.025,
    beta: float = 0.1,
    delta: float = 0.0,
    n_fix: float = 1.0,
    timing: Sequence[float] | None = None,
    sfu: str = "sfHSD",
    sfupar: float | None = -4.0,
    sfl: str = "sfHSD",
    sflpar: float | None = -2.0,
    r: int = 18,
    n_fix_surv: float | None = None,
) -> dict[str, Any]:
    """Exact pure-Python equivalent of `gsDesign::gsDesign()`."""
    if k < 1:
        raise ValueError("Number of looks k must be at least 1.")
    if not (0.0 < alpha < 0.5):
        raise ValueError("One-sided alpha must be in (0, 0.5).")
    if not (0.0 < beta < 1.0 - alpha):
        raise ValueError("Beta must satisfy 0 < beta < 1 - alpha.")
    if timing is None:
        t_arr = np.arange(1, k + 1, dtype=np.float64) / float(k)
    else:
        t_arr = np.asarray(timing, dtype=np.float64)
        if len(t_arr) != k:
            raise ValueError("Length of timing must equal number of looks k.")
        if np.any(t_arr <= 0.0) or np.any(np.diff(t_arr) <= 0.0) or abs(t_arr[-1] - 1.0) > 1e-6:
            raise ValueError("Information fractions must be strictly increasing in (0, 1] and end at 1.")
        t_arr = t_arr.copy()
        t_arr[-1] = 1.0

    z_alpha = float(stats.norm.isf(alpha))
    z_beta = float(stats.norm.isf(beta))
    delta_fix = z_alpha + z_beta

    # Handle k == 1 degenerate fixed design cleanly
    if k == 1:
        b = np.array([z_alpha], dtype=np.float64)
        a = np.array([-z_alpha], dtype=np.float64) if test_type == 2 else (np.array([z_alpha], dtype=np.float64) if test_type in (3, 4) else None)
        delta_seq = delta_fix
        inflation = 1.0
        falseposnb = np.array([alpha], dtype=np.float64) if test_type == 4 else None
    elif test_type == 1:
        if sfu in ("OF", "Pocock", "WT"):
            delta_wt = 0.0 if sfu == "OF" else (0.5 if sfu == "Pocock" else (0.0 if sfupar is None else float(sfupar)))
            b = _solve_fixed_family_boundaries(t_arr, alpha, delta_wt, symmetric=False, r=r)
        else:
            alpha_inc = spending_increments(sfu, alpha, t_arr, sfupar)
            b, _ = _solve_upper_spending_only(t_arr, alpha_inc, r=r)
        a = None
        a_eff = np.full(k, -EXTREME_Z, dtype=np.float64)
        def pwr_err(ds: float) -> float:
            _, up = gs_prob(a_eff, b, t_arr, ds, r=r)
            return float(np.sum(up)) - (1.0 - beta)
        lo_d, hi_d = delta_fix * 0.5, delta_fix * 2.5
        while pwr_err(lo_d) > 0.0:
            lo_d *= 0.5
        while pwr_err(hi_d) < 0.0:
            hi_d *= 1.5
        delta_seq = float(optimize.brentq(pwr_err, lo_d, hi_d, xtol=1e-12, rtol=1e-12, maxiter=200))
        inflation = (delta_seq / delta_fix) ** 2
        falseposnb = None
    elif test_type == 2:
        if sfu in ("OF", "Pocock", "WT"):
            delta_wt = 0.0 if sfu == "OF" else (0.5 if sfu == "Pocock" else (0.0 if sfupar is None else float(sfupar)))
            b = _solve_fixed_family_boundaries(t_arr, alpha, delta_wt, symmetric=True, r=r)
        else:
            alpha_inc = spending_increments(sfu, alpha, t_arr, sfupar)
            b = _solve_symmetric_spending(t_arr, alpha_inc, r=r)
        a = -b
        def pwr_err2(ds: float) -> float:
            _, up = gs_prob(a, b, t_arr, ds, r=r)
            return float(np.sum(up)) - (1.0 - beta)
        lo_d, hi_d = delta_fix * 0.5, delta_fix * 2.5
        while pwr_err2(lo_d) > 0.0:
            lo_d *= 0.5
        while pwr_err2(hi_d) < 0.0:
            hi_d *= 1.5
        delta_seq = float(optimize.brentq(pwr_err2, lo_d, hi_d, xtol=1e-12, rtol=1e-12, maxiter=200))
        inflation = (delta_seq / delta_fix) ** 2
        falseposnb = None
    elif test_type == 4:
        alpha_inc = spending_increments(sfu, alpha, t_arr, sfupar)
        beta_inc = spending_increments(sfl, beta, t_arr, sflpar)
        b, falseposnb = _solve_upper_spending_only(t_arr, alpha_inc, r=r)

        def resid4(ds: float) -> float:
            _, diff_k = _solve_lower_given_upper_and_delta(t_arr, b, beta_inc, ds, r=r)
            return diff_k

        lo_d, hi_d = delta_fix * 0.9, delta_fix * 1.15
        while resid4(lo_d) > 0.0 and lo_d > 0.05:
            lo_d *= 0.8
        while resid4(hi_d) <= 0.0 and hi_d < 30.0:
            hi_d *= 1.15
        delta_seq = float(optimize.brentq(resid4, lo_d, hi_d, xtol=1e-12, rtol=1e-12, maxiter=200))
        a, _ = _solve_lower_given_upper_and_delta(t_arr, b, beta_inc, delta_seq, r=r)
        inflation = (delta_seq / delta_fix) ** 2
    elif test_type == 3:
        alpha_inc = spending_increments(sfu, alpha, t_arr, sfupar)
        beta_inc = spending_increments(sfl, beta, t_arr, sflpar)

        def resid3(ds: float) -> float:
            _, _, diff_k = _solve_binding_given_delta(t_arr, alpha_inc, beta_inc, ds, r=r)
            return diff_k

        lo_d, hi_d = delta_fix * 0.9, delta_fix * 1.15
        while resid3(lo_d) > 0.0 and lo_d > 0.05:
            lo_d *= 0.8
        while resid3(hi_d) <= 0.0 and hi_d < 30.0:
            hi_d *= 1.15
        delta_seq = float(optimize.brentq(resid3, lo_d, hi_d, xtol=1e-12, rtol=1e-12, maxiter=200))
        a, b, _ = _solve_binding_given_delta(t_arr, alpha_inc, beta_inc, delta_seq, r=r)
        inflation = (delta_seq / delta_fix) ** 2
        falseposnb = None
    else:
        raise ValueError(f"Unsupported test_type: {test_type}")

    # Scale information / sample size
    if delta > 0.0:
        n_fix_eff = (delta_fix / delta) ** 2
        n_max = (delta_seq / delta) ** 2
        delta_out = float(delta)
    else:
        n_fix_eff = float(n_fix)
        n_max = n_fix_eff * inflation
        delta_out = delta_fix / math.sqrt(n_fix_eff)

    n_i = n_max * t_arr
    a_eff = a if a is not None else np.full(k, -EXTREME_Z, dtype=np.float64)

    lo0, up0 = gs_prob(a_eff, b, n_i, 0.0, r=r)
    lo1, up1 = gs_prob(a_eff, b, n_i, delta_out, r=r)

    lo0_out = lo0 if a is not None else None
    lo1_out = lo1 if a is not None else None

    en0 = _expected_n(n_i, lo0_out, up0)
    en1 = _expected_n(n_i, lo1_out, up1)

    max_n_surv = float(math.ceil(float(n_fix_surv) * inflation)) if n_fix_surv is not None else None

    return {
        "k": int(k),
        "test_type": int(test_type),
        "alpha": float(alpha),
        "beta": float(beta),
        "delta": float(delta_out),
        "n_fix": float(n_fix_eff),
        "n_max": float(n_max),
        "inflation": float(inflation),
        "timing": t_arr.tolist(),
        "n_i": n_i.tolist(),
        "upper_bound": b.tolist(),
        "lower_bound": a.tolist() if a is not None else None,
        "h0_upper": up0.tolist(),
        "h0_lower": lo0_out.tolist() if lo0_out is not None else None,
        "h1_upper": up1.tolist(),
        "h1_lower": lo1_out.tolist() if lo1_out is not None else None,
        "falseposnb": falseposnb.tolist() if falseposnb is not None else None,
        "en_h0": float(en0),
        "en_h1": float(en1),
        "n_fix_surv": float(n_fix_surv) if n_fix_surv is not None else None,
        "max_n_surv": float(max_n_surv) if max_n_surv is not None else None,
        "gs_surv_times": None,
        "gs_surv_enrolled": None,
        "gs_surv_fixed_enrolled": None,
        "gs_surv_fixed_time": None,
    }


# ---------------------------------------------------------------------------
# Fixed-design endpoint helpers matching `gsDesign::{nNormal,nBinomial,nEvents,nSurvival,nSurv,gsSurv}`
# ---------------------------------------------------------------------------


def n_normal(
    *,
    delta1: float,
    sd: float = 1.0,
    alpha: float = 0.025,
    beta: float = 0.1,
    ratio: float = 1.0,
    sided: int = 1,
) -> float:
    if delta1 == 0.0:
        raise ValueError("Effect size must be non-zero.")
    if sd <= 0.0:
        raise ValueError("Standard deviation must be positive.")
    if ratio <= 0.0:
        raise ValueError("Allocation ratio must be positive.")
    za = float(stats.norm.isf(alpha / float(sided)))
    zb = float(stats.norm.isf(beta))
    return float(((za + zb) * sd / abs(delta1)) ** 2 * ((1.0 + ratio) ** 2) / ratio)


def _binomial_restricted_mle(p1: float, p2: float, delta0: float, ratio: float, scale: str) -> tuple[float, float]:
    """Farrington-Manning / Miettinen-Nurminen constrained MLE under H0 for Difference, RR, or OR."""
    theta = ratio / (1.0 + ratio)  # proportion in group 2 = n2 / (n1 + n2)
    q1 = 1.0 / (1.0 + ratio)       # proportion in group 1
    q2 = theta

    if scale == "Difference":
        if abs(delta0) < 1e-15:
            pbar = q1 * p1 + q2 * p2
            return pbar, pbar
        # Maximize q1*(p1*log(p10) + (1-p1)*log(1-p10)) + q2*(p2*log(p10-d0) + (1-p2)*log(1-(p10-d0)))
        lo = max(1e-12, delta0 + 1e-12)
        hi = min(1.0 - 1e-12, 1.0 + delta0 - 1e-12)
        def score_diff(p10: float) -> float:
            p20 = p10 - delta0
            return q1 * (p1 / p10 - (1.0 - p1) / (1.0 - p10)) + q2 * (p2 / p20 - (1.0 - p2) / (1.0 - p20))
        p10 = float(optimize.brentq(score_diff, lo, hi, xtol=1e-14, rtol=1e-14))
        return p10, p10 - delta0

    if scale == "RR":
        r0 = math.exp(delta0)
        if abs(r0 - 1.0) < 1e-15:
            pbar = q1 * p1 + q2 * p2
            return pbar, pbar
        # p10 = r0 * p20; score equation in p20 in (0, min(1, 1/r0))
        lo = 1e-12
        hi = min(1.0, 1.0 / r0) - 1e-12
        def score_rr(p20: float) -> float:
            p10 = r0 * p20
            return q1 * r0 * (p1 / p10 - (1.0 - p1) / (1.0 - p10)) + q2 * (p2 / p20 - (1.0 - p2) / (1.0 - p20))
        p20 = float(optimize.brentq(score_rr, lo, hi, xtol=1e-14, rtol=1e-14))
        return r0 * p20, p20

    if scale == "OR":
        or0 = math.exp(delta0)
        if abs(or0 - 1.0) < 1e-15:
            pbar = q1 * p1 + q2 * p2
            return pbar, pbar
        # odds(p10) = or0 * odds(p20)
        lo = 1e-12
        hi = 1.0 - 1e-12
        def score_or(p20: float) -> float:
            o2 = p20 / (1.0 - p20)
            o1 = or0 * o2
            p10 = o1 / (1.0 + o1)
            # dp10/dp20 = or0 * (1-p10)^2 / (1-p20)^2 = p10*(1-p10) / (p20*(1-p20))
            return q1 * (p1 - p10) + q2 * (p2 - p20)
        p20 = float(optimize.brentq(score_or, lo, hi, xtol=1e-14, rtol=1e-14))
        o1 = or0 * p20 / (1.0 - p20)
        return o1 / (1.0 + o1), p20

    raise ValueError(f"Unsupported binomial scale: {scale}")


def n_binomial(
    *,
    p1: float,
    p2: float,
    alpha: float = 0.025,
    beta: float = 0.1,
    delta0: float = 0.0,
    ratio: float = 1.0,
    sided: int = 1,
    scale: str = "Difference",
) -> float:
    """Exact match to `gsDesign::nBinomial(p1, p2, alpha, beta, delta0, ratio, sided, scale)`."""
    if not (0.0 < p1 < 1.0 and 0.0 < p2 < 1.0):
        raise ValueError("Event probabilities p1 and p2 must be strictly between 0 and 1.")
    za = float(stats.norm.isf(alpha / float(sided)))
    zb = float(stats.norm.isf(beta))

    p10, p20 = _binomial_restricted_mle(p1, p2, delta0, ratio, scale)
    c = 1.0 + ratio

    if scale == "Difference":
        eff = (p1 - p2) - delta0
        if abs(eff) < 1e-15:
            raise ValueError("Alternative risk difference cannot equal null risk difference.")
        s0 = math.sqrt(c * (p10 * (1.0 - p10) + p20 * (1.0 - p20) / ratio))
        s1 = math.sqrt(c * (p1 * (1.0 - p1) + p2 * (1.0 - p2) / ratio))
        return float(((za * s0 + zb * s1) / abs(eff)) ** 2)

    if scale == "RR":
        r0 = math.exp(delta0)
        eff = p1 - r0 * p2
        if abs(eff) < 1e-15:
            raise ValueError("Alternative risk ratio cannot equal null risk ratio.")
        s0 = math.sqrt(c * (p10 * (1.0 - p10) + (r0 ** 2) * p20 * (1.0 - p20) / ratio))
        s1 = math.sqrt(c * (p1 * (1.0 - p1) + (r0 ** 2) * p2 * (1.0 - p2) / ratio))
        return float(((za * s0 + zb * s1) / abs(eff)) ** 2)

    if scale == "OR":
        lor1 = math.log((p1 / (1.0 - p1)) / (p2 / (1.0 - p2)))
        eff = lor1 - delta0
        if abs(eff) < 1e-15:
            raise ValueError("Alternative odds ratio cannot equal null odds ratio.")
        s0 = math.sqrt(c * (1.0 / (p10 * (1.0 - p10)) + 1.0 / (ratio * p20 * (1.0 - p20))))
        s1 = math.sqrt(c * (1.0 / (p1 * (1.0 - p1)) + 1.0 / (ratio * p2 * (1.0 - p2))))
        return float(((za * s0 + zb * s1) / abs(eff)) ** 2)

    raise ValueError(f"Unsupported binomial scale: {scale}")


def n_events(
    *,
    hr: float,
    alpha: float = 0.025,
    beta: float = 0.1,
    ratio: float = 1.0,
    sided: int = 1,
    hr0: float = 1.0,
) -> float:
    """Exact match to `gsDesign::nEvents()` (Schoenfeld formula)."""
    if hr <= 0.0 or hr0 <= 0.0 or abs(hr - hr0) < 1e-15:
        raise ValueError("Hazard ratios must be positive and distinct.")
    za = float(stats.norm.isf(alpha / float(sided)))
    zb = float(stats.norm.isf(beta))
    c = ratio / ((1.0 + ratio) ** 2)
    return float(((za + zb) / (math.log(hr) - math.log(hr0))) ** 2 / c)


def _event_prob_survival(lam: float, eta: float, ts: float, tr: float, entry: str, gamma: float) -> float:
    a = lam + eta
    if entry == "unif":
        if a <= 0.0 or tr <= 0.0:
            return float("nan")
        return (lam / a) * (1.0 - (math.exp(-a * (ts - tr)) - math.exp(-a * ts)) / (a * tr))
    if entry == "expo":
        if abs(gamma) < 1e-15 or abs(gamma - a) < 1e-12:
            return float("nan")
        denom = 1.0 - math.exp(-gamma * tr)
        if abs(denom) < 1e-15:
            return float("nan")
        term = gamma * (math.exp(-a * ts) - math.exp(-a * (ts - tr) - gamma * tr)) / ((gamma - a) * denom)
        return (lam / a) * (1.0 - term)
    raise ValueError(f"Unsupported survival entry: {entry}")


def n_survival(
    *,
    lambda1: float,
    lambda2: float,
    ts: float,
    tr: float,
    eta: float = 0.0,
    ratio: float = 1.0,
    alpha: float = 0.025,
    beta: float = 0.1,
    sided: int = 1,
    entry: str = "unif",
    gamma: float = 0.0,
) -> dict[str, float]:
    """Exact match to `gsDesign::nSurvival()` (Lachin & Foulkes 1986)."""
    if lambda1 <= 0.0 or lambda2 <= 0.0 or abs(lambda1 - lambda2) < 1e-15:
        raise ValueError("Control and experimental hazards must be positive and distinct.")
    if ts < tr or tr <= 0.0:
        raise ValueError("Study duration Ts must be >= accrual duration Tr > 0.")
    q1 = 1.0 / (1.0 + ratio)
    q2 = ratio / (1.0 + ratio)
    lbar = q1 * lambda1 + q2 * lambda2

    p1 = _event_prob_survival(lambda1, eta, ts, tr, entry, gamma)
    p2 = _event_prob_survival(lambda2, eta, ts, tr, entry, gamma)
    pbar = _event_prob_survival(lbar, eta, ts, tr, entry, gamma)
    if not (math.isfinite(p1) and math.isfinite(p2) and math.isfinite(pbar)) or min(p1, p2, pbar) <= 0.0:
        raise ValueError(
            "The subjects + events survival calculation returned no finite sample size. "
            "With exponential entry, this happens when gamma is 0 or equals a group's event + dropout hazard."
        )

    za = float(stats.norm.isf(alpha / float(sided)))
    zb = float(stats.norm.isf(beta))

    # Lachin-Foulkes (1986) log-hazard-ratio (`type="rr"`, default in gsDesign::nSurvival)
    s0 = math.sqrt((1.0 / pbar) * (1.0 / q1 + 1.0 / q2))
    s1 = math.sqrt(1.0 / (q1 * p1) + 1.0 / (q2 * p2))
    n_total = ((za * s0 + zb * s1) / abs(math.log(lambda1 / lambda2))) ** 2
    n_ev = n_total * (q1 * p1 + q2 * p2)
    return {"n": float(n_total), "nEvents": float(n_ev)}


def _expected_events_const_accrual(lam: float, eta: float, r_acc: float, t_cal: float, rate: float) -> float:
    """Expected events by calendar time `t_cal` under constant accrual `rate` on `[0, r_acc]`."""
    a = lam + eta
    u_max = min(t_cal, r_acc)
    if u_max <= 0.0 or a <= 0.0:
        return 0.0
    # integral_{0}^{u_max} rate * (lam / a) * (1 - exp(-a * (t_cal - u))) du
    return float(rate * (lam / a) * (u_max - (math.exp(-a * (t_cal - u_max)) - math.exp(-a * t_cal)) / a))


def _surv_unit_info(
    *,
    lambda_c: float,
    hr: float,
    hr0: float,
    eta: float,
    r_acc: float,
    t_cal: float,
    gamma: float,
    ratio: float,
    method: str,
) -> tuple[float, float, float, float]:
    """Compute `(e_total, i0_unit, i1_unit, theta)` at calendar time `t_cal` for accrual rate `gamma`."""
    q_c = 1.0 / (1.0 + ratio)
    q_e = ratio / (1.0 + ratio)
    lam_e = lambda_c * hr

    e_c1 = _expected_events_const_accrual(lambda_c, eta, r_acc, t_cal, gamma * q_c)
    e_e1 = _expected_events_const_accrual(lam_e, eta, r_acc, t_cal, gamma * q_e)
    e_tot = e_c1 + e_e1

    theta = abs(math.log(hr0) - math.log(hr))
    # Null hazards matching gsDesign::nSurv (Lachin-Foulkes null event rate matches overall average hazard)
    # Wait: in gsDesign::nSurv, e_C0 and e_E0 use lambda_C0 = (q_c*lam_c + q_e*lam_e) / (q_c + q_e*hr0)
    lam_bar = q_c * lambda_c + q_e * lam_e
    lam_c0 = lam_bar / (q_c + q_e * hr0)
    lam_e0 = lam_c0 * hr0
    e_c0 = _expected_events_const_accrual(lam_c0, eta, r_acc, t_cal, gamma * q_c)
    e_e0 = _expected_events_const_accrual(lam_e0, eta, r_acc, t_cal, gamma * q_e)

    if method == "LachinFoulkes":
        i0 = 1.0 / (1.0 / max(e_c0, 1e-30) + 1.0 / max(e_e0, 1e-30))
        i1 = 1.0 / (1.0 / max(e_c1, 1e-30) + 1.0 / max(e_e1, 1e-30))
        return e_tot, i0, i1, theta

    if method == "Schoenfeld":
        c = q_c * q_e
        return e_tot, e_tot * c, e_tot * c, theta

    if method == "Freedman":
        # Freedman uses p_E = r*hr / (1 + r*hr), p_0 = r*hr0 / (1 + r*hr0)
        p1 = (ratio * hr) / (1.0 + ratio * hr)
        p0 = (ratio * hr0) / (1.0 + ratio * hr0)
        # Map onto canonical Z scale: theta_eff = |p0 - p1| / sqrt(p0*(1-p0))
        v0 = p0 * (1.0 - p0)
        v1 = p1 * (1.0 - p1)
        # Scale info so (za/sqrt(i0) + zb/sqrt(i1)) = |p0-p1| => multiply by (|p0-p1|/theta)^2
        scale_sq = ((p0 - p1) / max(theta, 1e-15)) ** 2
        return e_tot, (e_tot / v0) * scale_sq, (e_tot / v1) * scale_sq, theta

    if method == "BernsteinLagakos":
        # Under Bernstein-Lagakos, null and alt variance both evaluated with control/exp split under H1
        i1 = 1.0 / (1.0 / max(e_c1, 1e-30) + 1.0 / max(e_e1, 1e-30))
        return e_tot, i1, i1, theta

    raise ValueError(f"Unsupported gsSurv method: {method}")


def n_surv(
    *,
    lambda_c: float,
    hr: float,
    hr0: float = 1.0,
    eta: float = 0.0,
    gamma: float = 1.0,
    r_acc: float = 12.0,
    minfup: float = 12.0,
    ratio: float = 1.0,
    alpha: float = 0.025,
    beta: float = 0.1,
    sided: int = 1,
    method: str = "LachinFoulkes",
) -> dict[str, float]:
    """Fixed-design survival sample size & events matching `gsDesign::nSurv()`."""
    t_total = r_acc + minfup
    e_unit, i0_unit, i1_unit, theta = _surv_unit_info(
        lambda_c=lambda_c,
        hr=hr,
        hr0=hr0,
        eta=eta,
        r_acc=r_acc,
        t_cal=t_total,
        gamma=gamma,
        ratio=ratio,
        method=method,
    )
    if theta <= 1e-15 or e_unit <= 0.0:
        raise ValueError("Invalid survival parameters (zero effect or zero expected events).")

    za = float(stats.norm.isf(alpha / float(sided)))
    zb = float(stats.norm.isf(beta))
    # Since I_0 and I_1 both scale linearly with accrual scale factor `s`,
    # za / sqrt(s * i0) + zb / sqrt(s * i1) = theta => sqrt(s) = (za/sqrt(i0) + zb/sqrt(i1)) / theta
    sqrt_s = (za / math.sqrt(i0_unit) + zb / math.sqrt(i1_unit)) / theta
    s = sqrt_s ** 2
    d_fix = e_unit * s
    n_fix = gamma * s * r_acc
    return {
        "d": float(d_fix),
        "n": float(n_fix),
        "gamma_scaled": float(gamma * s),
        "T": float(t_total),
        "theta": float(theta),
        "i0_ratio": float(i0_unit / e_unit),
        "i1_ratio": float(i1_unit / e_unit),
    }


def gs_surv(
    *,
    k: int = 3,
    test_type: int = 4,
    alpha: float = 0.025,
    beta: float = 0.1,
    timing: Sequence[float] | None = None,
    sfu: str = "sfHSD",
    sfupar: float | None = -4.0,
    sfl: str = "sfHSD",
    sflpar: float | None = -2.0,
    r: int = 18,
    lambda_c: float = 0.1155,
    hr: float = 0.7,
    hr0: float = 1.0,
    eta: float = 0.0,
    gamma: float = 1.0,
    r_acc: float = 12.0,
    minfup: float = 12.0,
    ratio: float = 1.0,
    method: str = "LachinFoulkes",
) -> dict[str, Any]:
    """Group sequential survival design matching `gsDesign::gsSurv()`."""
    sided = 2 if test_type == 2 else 1
    alpha_fixed = (2.0 * alpha) if test_type == 2 else alpha
    fixed = n_surv(
        lambda_c=lambda_c,
        hr=hr,
        hr0=hr0,
        eta=eta,
        gamma=gamma,
        r_acc=r_acc,
        minfup=minfup,
        ratio=ratio,
        alpha=alpha_fixed,
        beta=beta,
        sided=sided,
        method=method,
    )

    des = gs_design(
        k=k,
        test_type=test_type,
        alpha=alpha,
        beta=beta,
        delta=0.0,
        n_fix=fixed["d"],
        timing=timing,
        sfu=sfu,
        sfupar=sfupar,
        sfl=sfl,
        sflpar=sflpar,
        r=r,
    )

    # Scale accrual rate by design inflation factor so final analysis hits max events at T = r_acc + minfup
    inflation = des["inflation"]
    gamma_seq = fixed["gamma_scaled"] * inflation
    t_final = fixed["T"]
    q_c = 1.0 / (1.0 + ratio)
    q_e = ratio / (1.0 + ratio)
    lam_e = lambda_c * hr

    def events_at_t(t_cal: float) -> float:
        return (
            _expected_events_const_accrual(lambda_c, eta, r_acc, t_cal, gamma_seq * q_c)
            + _expected_events_const_accrual(lam_e, eta, r_acc, t_cal, gamma_seq * q_e)
        )

    times: list[float] = []
    enrolled: list[float] = []
    n_i = des["n_i"]
    for idx, target_ev in enumerate(n_i):
        if idx == len(n_i) - 1:
            t_j = t_final
        else:
            t_j = float(
                optimize.brentq(
                    lambda t_c: events_at_t(t_c) - float(target_ev),
                    1e-9,
                    t_final * 1.0001,
                    xtol=1e-10,
                    rtol=1e-10,
                )
            )
        times.append(t_j)
        enrolled.append(float(gamma_seq * min(t_j, r_acc)))

    des["gs_surv_times"] = times
    des["gs_surv_enrolled"] = enrolled
    des["gs_surv_fixed_enrolled"] = float(fixed["n"])
    des["gs_surv_fixed_time"] = float(t_final)
    des["max_n_surv"] = float(enrolled[-1])
    des["n_fix_surv"] = float(fixed["n"])
    return des
