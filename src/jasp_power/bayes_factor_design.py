"""Fixed-N Bayes Factor Design (`BayesFactorDesign`) matching Classic JASP / `bfpwr`."""

from __future__ import annotations

import math
from typing import Any

import altair as alt
import numpy as np
import polars as pl
from pydantic import field_validator

import jasp

from ._bf_common import (
    BaseBayesFactorOptions,
    emit_observed_analysis,
    emit_prior_plots,
    emit_priors_table,
    evidence_threshold_label,
    format_prior_strings,
    resolve_bf_spec,
)
from ._bfpwr_engine import (
    nbf01,
    nbinbf01,
    nnmbf01,
    ntbf01,
    pbf01,
    pbinbf01,
    pnmbf01,
    ptbf01,
)
from ._common import (
    CITATIONS,
    coerce_bool,
    coerce_int,
    filter_finite_xy,
    format_bf_value,
    format_num,
    format_prob,
    make_footnotes,
    resolve_jasp_palette,
    vl_legend,
)


class BayesFactorDesignOptions(BaseBayesFactorOptions):
    sampleSize: int = 100
    minimumSampleSize: int = 10
    maximumSampleSize: int = 10000
    evidenceProbabilitiesByEffectSize: bool = False
    evidenceProbabilitiesBySampleSize: bool = False
    logSampleSizeAxis: bool = True

    @field_validator("sampleSize", "minimumSampleSize", "maximumSampleSize", mode="before")
    @classmethod
    def _v_bfd_int(cls, v: Any) -> int:
        return coerce_int(v)

    @field_validator(
        "evidenceProbabilitiesByEffectSize",
        "evidenceProbabilitiesBySampleSize",
        "logSampleSizeAxis",
        mode="before",
    )
    @classmethod
    def _v_bfd_bool(cls, v: Any) -> bool:
        return coerce_bool(v)


# ---------------------------------------------------------------------------
# Internal Dispatch Helpers
# ---------------------------------------------------------------------------


def _eval_fixed_prob(
    *,
    is_t: bool,
    is_bin: bool,
    t_type: str,
    ratio: float,
    usd: float,
    prior_kind: str,
    alternative: str,
    null_val: float,
    pm: float,
    psd: float,
    pdf: float,
    a: float,
    b: float,
    bin_null_type: str,
    dpm: float,
    dpsd: float,
    dp: float | None,
    da: float,
    db: float,
    dl: float,
    du: float,
    k: float,
    n: int,
    lower_tail: bool,
    t_range_mode: str,
    t_lo: float,
    t_hi: float,
) -> float:
    if is_bin:
        return pbinbf01(
            k=k,
            n=n,
            p0=null_val,
            a=a,
            b=b,
            null_type=bin_null_type,
            alternative=alternative,
            dp=dp,
            da=da,
            db=db,
            d_lower=dl,
            d_upper=du,
            lower_tail=lower_tail,
        )
    if is_t:
        return ptbf01(
            k=k,
            n=float(n),
            null=null_val,
            plocation=pm,
            pscale=psd,
            pdf=pdf,
            dpm=dpm,
            dpsd=dpsd,
            test_type=t_type,
            ratio=ratio,
            lower_tail=lower_tail,
            alternative=alternative,
            t_range_mode=t_range_mode,
            t_lo=t_lo,
            t_hi=t_hi,
        )
    if prior_kind == "moment":
        return pnmbf01(
            k=k,
            n=float(n),
            usd=usd,
            null=null_val,
            psd=psd,
            dpm=dpm,
            dpsd=dpsd,
            lower_tail=lower_tail,
            alternative=alternative,
        )
    return pbf01(
        k=k,
        n=float(n),
        usd=usd,
        null=null_val,
        pm=pm,
        psd=0.0 if prior_kind == "point" else psd,
        dpm=dpm,
        dpsd=dpsd,
        lower_tail=lower_tail,
        alternative=alternative,
        directional=(prior_kind == "directional"),
    )


def _solve_fixed_n(
    *,
    is_t: bool,
    is_bin: bool,
    t_type: str,
    ratio: float,
    usd: float,
    prior_kind: str,
    alternative: str,
    null_val: float,
    pm: float,
    psd: float,
    pdf: float,
    a: float,
    b: float,
    bin_null_type: str,
    dpm: float,
    dpsd: float,
    dp: float | None,
    da: float,
    db: float,
    dl: float,
    du: float,
    k: float,
    target_power: float,
    lower_tail: bool,
    n_min: int,
    n_max: int,
    t_range_mode: str,
    t_lo: float,
    t_hi: float,
) -> int | None:
    if is_bin:
        return nbinbf01(
            k=k,
            power=target_power,
            p0=null_val,
            a=a,
            b=b,
            null_type=bin_null_type,
            alternative=alternative,
            dp=dp,
            da=da,
            db=db,
            d_lower=dl,
            d_upper=du,
            lower_tail=lower_tail,
            n_min=n_min,
            n_max=n_max,
        )
    if is_t:
        return ntbf01(
            k=k,
            power=target_power,
            null=null_val,
            plocation=pm,
            pscale=psd,
            pdf=pdf,
            dpm=dpm,
            dpsd=dpsd,
            test_type=t_type,
            ratio=ratio,
            lower_tail=lower_tail,
            alternative=alternative,
            n_min=n_min,
            n_max=n_max,
            t_range_mode=t_range_mode,
            t_lo=t_lo,
            t_hi=t_hi,
        )
    if prior_kind == "moment":
        return nnmbf01(
            k=k,
            power=target_power,
            usd=usd,
            null=null_val,
            psd=psd,
            dpm=dpm,
            dpsd=dpsd,
            lower_tail=lower_tail,
            alternative=alternative,
            n_min=n_min,
            n_max=n_max,
        )
    return nbf01(
        k=k,
        power=target_power,
        usd=usd,
        null=null_val,
        pm=pm,
        psd=0.0 if prior_kind == "point" else psd,
        dpm=dpm,
        dpsd=dpsd,
        lower_tail=lower_tail,
        alternative=alternative,
        directional=(prior_kind == "directional"),
        n_min=n_min,
        n_max=n_max,
    )


def _eval_outcome_at_n(n: int, kw: dict[str, Any], under: str) -> dict[str, float]:
    dpm = kw["dpm_h1"] if under == "h1" else kw["dpm_h0"]
    dpsd = kw["dpsd_h1"] if under == "h1" else kw["dpsd_h0"]
    dp = kw["dp_h1"] if under == "h1" else kw["dp_h0"]
    da = kw["da_h1"] if under == "h1" else kw["da_h0"]
    db = kw["db_h1"] if under == "h1" else kw["db_h0"]
    dl = kw["dl_h1"] if under == "h1" else kw["dl_h0"]
    du = kw["du_h1"] if under == "h1" else kw["du_h0"]

    common = {
        "is_t": kw["is_t"],
        "is_bin": kw["is_bin"],
        "t_type": kw["t_type"],
        "ratio": kw["ratio"],
        "usd": kw["usd"],
        "prior_kind": kw["prior_kind"],
        "alternative": kw["alternative"],
        "null_val": kw["null_val"],
        "pm": kw["pm"],
        "psd": kw["psd"],
        "pdf": kw["pdf"],
        "a": kw["a"],
        "b": kw["b"],
        "bin_null_type": kw["bin_null_type"],
        "dpm": dpm,
        "dpsd": dpsd,
        "dp": dp,
        "da": da,
        "db": db,
        "dl": dl,
        "du": du,
        "n": n,
        "t_range_mode": kw["t_range_mode"],
        "t_lo": kw["t_lo"],
        "t_hi": kw["t_hi"],
    }
    p_h1 = _eval_fixed_prob(**common, k=kw["k1"], lower_tail=True)
    p_h0 = _eval_fixed_prob(**common, k=kw["k0"], lower_tail=False)
    p_indec = max(0.0, 1.0 - p_h1 - p_h0)
    return {"alternative": p_h1, "null": p_h0, "undecided": p_indec}


# ---------------------------------------------------------------------------
# Granular Cached Compute Steps
# ---------------------------------------------------------------------------


@jasp.step(cache="auto")
def _compute_bfd_core(
    calculation_target: str,
    sample_size_basis: str,
    sample_size: int,
    min_n: int,
    max_n: int,
    is_t: bool,
    is_bin: bool,
    is_ind: bool,
    t_type: str,
    ratio: float,
    usd: float,
    k1: float,
    k0: float,
    target_h1: float,
    target_h0: float,
    prior_kind: str,
    alternative: str,
    null_val: float,
    pm: float,
    psd: float,
    pdf: float,
    a: float,
    b: float,
    bin_null_type: str,
    dpm_h1: float,
    dpsd_h1: float,
    dpm_h0: float,
    dpsd_h0: float,
    dp_h1: float | None,
    dp_h0: float | None,
    da_h1: float,
    db_h1: float,
    dl_h1: float,
    du_h1: float,
    da_h0: float,
    db_h0: float,
    dl_h0: float,
    du_h0: float,
    t_range_mode: str,
    t_lo: float,
    t_hi: float,
) -> dict[str, Any]:
    """Granular cached fixed-N BF design computation."""
    kw = dict(
        is_t=is_t, is_bin=is_bin, t_type=t_type, ratio=ratio, usd=usd, k1=k1, k0=k0,
        prior_kind=prior_kind, alternative=alternative, null_val=null_val, pm=pm, psd=psd, pdf=pdf,
        a=a, b=b, bin_null_type=bin_null_type,
        dpm_h1=dpm_h1, dpsd_h1=dpsd_h1, dpm_h0=dpm_h0, dpsd_h0=dpsd_h0,
        dp_h1=dp_h1, dp_h0=dp_h0, da_h1=da_h1, db_h1=db_h1, dl_h1=dl_h1, du_h1=du_h1,
        da_h0=da_h0, db_h0=db_h0, dl_h0=dl_h0, du_h0=du_h0,
        t_range_mode=t_range_mode, t_lo=t_lo, t_hi=t_hi,
    )

    if calculation_target == "evidenceProbability":
        if sample_size < 2:
            raise ValueError("Sample size must be at least 2.")
        out_h1 = _eval_outcome_at_n(sample_size, kw, "h1")
        out_h0 = _eval_outcome_at_n(sample_size, kw, "h0")
        n2 = int(math.ceil(sample_size * ratio)) if is_ind else None
        return {
            "mode": "evidenceProbability",
            "n_h1": sample_size,
            "n2_h1": n2,
            "n_h0": sample_size,
            "n2_h0": n2,
            "combined_n": sample_size,
            "outcome_h1": out_h1,
            "outcome_h0": out_h0,
            "reached_h1": True,
            "reached_h0": True,
        }

    # calculationTarget == "sampleSize"
    if min_n < 2 or max_n < min_n:
        raise ValueError("Sample-size search range must satisfy 2 <= minimumSampleSize <= maximumSampleSize.")

    common_base = {
        "is_t": is_t, "is_bin": is_bin, "t_type": t_type, "ratio": ratio, "usd": usd,
        "prior_kind": prior_kind, "alternative": alternative, "null_val": null_val,
        "pm": pm, "psd": psd, "pdf": pdf, "a": a, "b": b, "bin_null_type": bin_null_type,
        "n_min": min_n, "n_max": max_n, "t_range_mode": t_range_mode, "t_lo": t_lo, "t_hi": t_hi,
    }

    need_h1 = sample_size_basis in ("eachHypothesis", "bothHypotheses", "alternativeHypothesis")
    need_h0 = sample_size_basis in ("eachHypothesis", "bothHypotheses", "nullHypothesis")

    n_h1: int | None = None
    n_h0: int | None = None
    if need_h1:
        n_h1 = _solve_fixed_n(
            **common_base,
            dpm=dpm_h1, dpsd=dpsd_h1, dp=dp_h1, da=da_h1, db=db_h1, dl=dl_h1, du=du_h1,
            k=k1, target_power=target_h1, lower_tail=True,
        )
    if need_h0:
        n_h0 = _solve_fixed_n(
            **common_base,
            dpm=dpm_h0, dpsd=dpsd_h0, dp=dp_h0, da=da_h0, db=db_h0, dl=dl_h0, du=du_h0,
            k=k0, target_power=target_h0, lower_tail=False,
        )

    reached_h1 = (n_h1 is not None) if need_h1 else True
    reached_h0 = (n_h0 is not None) if need_h0 else True

    if sample_size_basis == "bothHypotheses":
        if n_h1 is not None and n_h0 is not None:
            n_comb = max(n_h1, n_h0)
            n_use_h1: int | None = n_comb
            n_use_h0: int | None = n_comb
        else:
            n_comb = None
            n_use_h1 = n_h1
            n_use_h0 = n_h0
    elif sample_size_basis == "alternativeHypothesis":
        n_comb = n_h1
        n_use_h1 = n_h1
        n_use_h0 = n_h1
    elif sample_size_basis == "nullHypothesis":
        n_comb = n_h0
        n_use_h1 = n_h0
        n_use_h0 = n_h0
    else:
        n_comb = max(n_h1, n_h0) if (n_h1 is not None and n_h0 is not None) else None
        n_use_h1 = n_h1
        n_use_h0 = n_h0

    out_h1 = _eval_outcome_at_n(n_use_h1, kw, "h1") if n_use_h1 is not None else None
    out_h0 = _eval_outcome_at_n(n_use_h0, kw, "h0") if n_use_h0 is not None else None

    return {
        "mode": "sampleSize",
        "n_h1": n_use_h1,
        "n2_h1": int(math.ceil(n_use_h1 * ratio)) if (is_ind and n_use_h1 is not None) else None,
        "n_h0": n_use_h0,
        "n2_h0": int(math.ceil(n_use_h0 * ratio)) if (is_ind and n_use_h0 is not None) else None,
        "raw_n_h1": n_h1,
        "raw_n_h0": n_h0,
        "combined_n": n_comb,
        "outcome_h1": out_h1,
        "outcome_h0": out_h0,
        "reached_h1": reached_h1,
        "reached_h0": reached_h0,
    }


@jasp.step(cache="auto")
def _compute_bfd_effect_curve(
    n_eval: int,
    curve_points: int,
    is_t: bool,
    is_bin: bool,
    t_type: str,
    ratio: float,
    usd: float,
    k1: float,
    k0: float,
    prior_kind: str,
    alternative: str,
    null_val: float,
    pm: float,
    psd: float,
    pdf: float,
    a: float,
    b: float,
    bin_null_type: str,
    dpm_h1: float,
    dpm_h0: float,
    t_range_mode: str,
    t_lo: float,
    t_hi: float,
) -> dict[str, Any]:
    """Compute evidence probabilities across a grid of point effect sizes."""
    pts = max(10, min(int(curve_points), 300))
    if is_bin:
        xs = np.linspace(0.01, 0.99, pts)
    else:
        span = max(1.0, abs(dpm_h1 - null_val) * 2.0, psd * 2.5 if psd > 0 else 1.0)
        lo = min(null_val, dpm_h1, dpm_h0) - 0.5 * span
        hi = max(null_val, dpm_h1, dpm_h0) + 0.5 * span
        xs = np.linspace(lo, hi, pts)

    p_h1_arr: list[float] = []
    p_h0_arr: list[float] = []
    p_in_arr: list[float] = []
    for xv in xs:
        jasp.check_cancelled()
        common = dict(
            is_t=is_t, is_bin=is_bin, t_type=t_type, ratio=ratio, usd=usd,
            prior_kind=prior_kind, alternative=alternative, null_val=null_val,
            pm=pm, psd=psd, pdf=pdf, a=a, b=b, bin_null_type=bin_null_type,
            dpm=float(xv), dpsd=0.0, dp=float(xv) if is_bin else None,
            da=1.0, db=1.0, dl=0.0, du=1.0, n=n_eval,
            t_range_mode=t_range_mode, t_lo=t_lo, t_hi=t_hi,
        )
        ph1 = _eval_fixed_prob(**common, k=k1, lower_tail=True)
        ph0 = _eval_fixed_prob(**common, k=k0, lower_tail=False)
        p_h1_arr.append(ph1)
        p_h0_arr.append(ph0)
        p_in_arr.append(max(0.0, 1.0 - ph1 - ph0))

    return {"x": xs.tolist(), "p_h1": p_h1_arr, "p_h0": p_h0_arr, "p_indec": p_in_arr}


@jasp.step(cache="auto")
def _compute_bfd_sample_size_curve(
    n_lo: int,
    n_hi: int,
    curve_points: int,
    log_axis: bool,
    is_t: bool,
    is_bin: bool,
    t_type: str,
    ratio: float,
    usd: float,
    k1: float,
    k0: float,
    prior_kind: str,
    alternative: str,
    null_val: float,
    pm: float,
    psd: float,
    pdf: float,
    a: float,
    b: float,
    bin_null_type: str,
    dpm_h1: float,
    dpsd_h1: float,
    dpm_h0: float,
    dpsd_h0: float,
    dp_h1: float | None,
    dp_h0: float | None,
    da_h1: float,
    db_h1: float,
    dl_h1: float,
    du_h1: float,
    da_h0: float,
    db_h0: float,
    dl_h0: float,
    du_h0: float,
    t_range_mode: str,
    t_lo: float,
    t_hi: float,
) -> dict[str, Any]:
    """Compute evidence probabilities across a sample-size grid under H1 and H0."""
    pts = max(8, min(int(curve_points), 150))
    lo = max(2, int(n_lo))
    hi = max(lo + 1, int(n_hi))
    if log_axis:
        n_grid = np.unique(np.round(np.geomspace(lo, hi, pts)).astype(int))
    else:
        n_grid = np.unique(np.round(np.linspace(lo, hi, pts)).astype(int))

    kw = dict(
        is_t=is_t, is_bin=is_bin, t_type=t_type, ratio=ratio, usd=usd, k1=k1, k0=k0,
        prior_kind=prior_kind, alternative=alternative, null_val=null_val, pm=pm, psd=psd, pdf=pdf,
        a=a, b=b, bin_null_type=bin_null_type,
        dpm_h1=dpm_h1, dpsd_h1=dpsd_h1, dpm_h0=dpm_h0, dpsd_h0=dpsd_h0,
        dp_h1=dp_h1, dp_h0=dp_h0, da_h1=da_h1, db_h1=db_h1, dl_h1=dl_h1, du_h1=du_h1,
        da_h0=da_h0, db_h0=db_h0, dl_h0=dl_h0, du_h0=du_h0,
        t_range_mode=t_range_mode, t_lo=t_lo, t_hi=t_hi,
    )

    h1_alt, h1_null, h1_ind = [], [], []
    h0_alt, h0_null, h0_ind = [], [], []
    ns = [int(x) for x in n_grid]
    for nv in ns:
        jasp.check_cancelled()
        o1 = _eval_outcome_at_n(nv, kw, "h1")
        o0 = _eval_outcome_at_n(nv, kw, "h0")
        h1_alt.append(o1["alternative"])
        h1_null.append(o1["null"])
        h1_ind.append(o1["undecided"])
        h0_alt.append(o0["alternative"])
        h0_null.append(o0["null"])
        h0_ind.append(o0["undecided"])

    return {
        "n": ns,
        "h1_alt": h1_alt, "h1_null": h1_null, "h1_indec": h1_ind,
        "h0_alt": h0_alt, "h0_null": h0_null, "h0_indec": h0_ind,
    }


# ---------------------------------------------------------------------------
# Theme-free VL6 Curve Plot Builders
# ---------------------------------------------------------------------------


def _build_evidence_curve_chart(
    x: list[float],
    p_h1: list[float],
    p_h0: list[float],
    p_indec: list[float],
    *,
    x_title: str,
    log_x: bool,
    opts: BayesFactorDesignOptions,
    ref_x: float | None = None,
) -> alt.LayerChart:
    cats = ["Evidence for H₁", "Inconclusive", "Evidence for H₀"]
    rows: list[dict[str, Any]] = []
    for xv, a1, ind, a0 in zip(x, p_h1, p_indec, p_h0):
        if math.isfinite(xv):
            if math.isfinite(a1):
                rows.append({"x": float(xv), "prob": float(a1), "outcome": cats[0]})
            if math.isfinite(ind):
                rows.append({"x": float(xv), "prob": float(ind), "outcome": cats[1]})
            if math.isfinite(a0):
                rows.append({"x": float(xv), "prob": float(a0), "outcome": cats[2]})

    df = pl.DataFrame(rows)
    colors = resolve_jasp_palette(opts.colorPalette, 3)
    legend = vl_legend(opts.legendPosition, title="Outcome")
    x_scale = alt.Scale(type="log" if log_x else "linear", domain=[min(x), max(x)], nice=False)
    y_scale = alt.Scale(domain=[0.0, 1.0], nice=False)
    y_axis = alt.Axis(format="%")

    color_enc = alt.Color(
        "outcome:N",
        title="Outcome",
        scale=alt.Scale(domain=cats, range=colors),
        legend=legend,
    )
    lines = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.2, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=x_scale),
            y=alt.Y("prob:Q", title="Probability", scale=y_scale, axis=y_axis),
            color=color_enc,
            tooltip=[
                alt.Tooltip("outcome:N", title="Outcome"),
                alt.Tooltip("x:Q", format=".3g" if not log_x else ".0f", title=x_title),
                alt.Tooltip("prob:Q", format=".3f", title="Probability"),
            ],
        )
    )
    layers: list[alt.Chart] = [lines]
    if ref_x is not None and math.isfinite(ref_x) and min(x) <= ref_x <= max(x):
        layers.append(
            alt.Chart(pl.DataFrame([{"x": float(ref_x)}]))
            .mark_rule(strokeDash=[5, 4], strokeWidth=1.3, opacity=0.7, clip=True)
            .encode(x=alt.X("x:Q", title=x_title, scale=x_scale))
        )
    return (
        alt.layer(*layers)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=opts.plotWidth, height=opts.plotHeight)
    )


def _build_combined_sample_size_chart(
    curve: dict[str, Any],
    *,
    x_title: str,
    log_x: bool,
    opts: BayesFactorDesignOptions,
) -> alt.LayerChart:
    cats = ["Evidence for H₁", "Inconclusive", "Evidence for H₀"]
    rows: list[dict[str, Any]] = []
    for nv, a1, ind1, n1, a0, ind0, n0 in zip(
        curve["n"],
        curve["h1_alt"], curve["h1_indec"], curve["h1_null"],
        curve["h0_alt"], curve["h0_indec"], curve["h0_null"],
    ):
        rows.append({"x": float(nv), "prob": float(a1), "outcome": cats[0], "under": "Under H₁"})
        rows.append({"x": float(nv), "prob": float(ind1), "outcome": cats[1], "under": "Under H₁"})
        rows.append({"x": float(nv), "prob": float(n1), "outcome": cats[2], "under": "Under H₁"})
        rows.append({"x": float(nv), "prob": float(a0), "outcome": cats[0], "under": "Under H₀"})
        rows.append({"x": float(nv), "prob": float(ind0), "outcome": cats[1], "under": "Under H₀"})
        rows.append({"x": float(nv), "prob": float(n0), "outcome": cats[2], "under": "Under H₀"})

    df = pl.DataFrame(rows)
    colors = resolve_jasp_palette(opts.colorPalette, 3)
    x_scale = alt.Scale(type="log" if log_x else "linear", domain=[min(curve["n"]), max(curve["n"])], nice=False)
    y_scale = alt.Scale(domain=[0.0, 1.0], nice=False)
    y_axis = alt.Axis(format="%")

    chart = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.2, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=x_scale),
            y=alt.Y("prob:Q", title="Probability", scale=y_scale, axis=y_axis),
            color=alt.Color(
                "outcome:N",
                title="Outcome",
                scale=alt.Scale(domain=cats, range=colors),
                legend=vl_legend(opts.legendPosition, title="Outcome"),
            ),
            strokeDash=alt.StrokeDash(
                "under:N",
                title="Design Prior",
                scale=alt.Scale(domain=["Under H₁", "Under H₀"], range=[[1, 0], [6, 4]]),
                legend=vl_legend(opts.legendPosition, title="Design Prior"),
            ),
            tooltip=[
                alt.Tooltip("under:N", title="Design Prior"),
                alt.Tooltip("outcome:N", title="Outcome"),
                alt.Tooltip("x:Q", format=".0f", title=x_title),
                alt.Tooltip("prob:Q", format=".3f", title="Probability"),
            ],
        )
        .properties(width=opts.plotWidth, height=opts.plotHeight)
    )
    return alt.layer(chart).resolve_scale(color="shared", strokeDash="shared").resolve_legend(color="shared", strokeDash="shared")


# ---------------------------------------------------------------------------
# Report Text & R Code Generation
# ---------------------------------------------------------------------------


def _build_bfd_report_text(
    opts: BayesFactorDesignOptions,
    spec: dict[str, Any],
    core: dict[str, Any],
) -> str:
    latex = opts.generateReportLatexFormattedOutput
    ps = format_prior_strings(opts, spec)
    bf10_sym = r"$\text{BF}_{10}$" if latex else "BF₁₀"
    bf01_sym = r"$\text{BF}_{01}$" if latex else "BF₀₁"
    h1_sym = r"$H_1$" if latex else "H₁"
    h0_sym = r"$H_0$" if latex else "H₀"
    t1 = format_bf_value(spec["thresh_h1"])
    t0 = format_bf_value(spec["thresh_h0"])

    p1_str = format_prob(core["outcome_h1"]["alternative"], 3, latex=latex) if core["outcome_h1"] else "NA"
    p0_str = format_prob(core["outcome_h0"]["null"], 3, latex=latex) if core["outcome_h0"] else "NA"
    n_h1 = core["n_h1"]
    n_h0 = core["n_h0"]

    return (
        f"We conducted a fixed-n Bayes factor design analysis using {opts.statisticalTest}. "
        f"For the analysis prior under {h1_sym}, we specified {ps['analysis_h1']} "
        f"[analysis prior justification], tested against {ps['analysis_h0']} under {h0_sym}. "
        f"For the design priors, we specified {ps['design_h1']} under {h1_sym} and {ps['design_h0']} under {h0_sym} "
        f"[design prior justification].\n\n"
        f"Targeting compelling evidence for {h1_sym} ({bf10_sym} ≥ {t1}) and {h0_sym} ({bf01_sym} ≥ {t0}), "
        f"the planned sample size is N = {n_h1} (achieving probability {p1_str} under {h1_sym}) "
        f"and N = {n_h0} (achieving probability {p0_str} under {h0_sym})."
    )


def _build_bfd_r_code(opts: BayesFactorDesignOptions, spec: dict[str, Any]) -> str:
    is_ss = opts.calculationTarget == "sampleSize"
    k1_str = f"1/{format_bf_value(spec['thresh_h1'])}"
    k0_str = f"{format_bf_value(spec['thresh_h0'])}"
    alt_r = {"twoSided": "two.sided", "greater": "greater", "less": "less"}[spec["alternative"]]

    def _call(fn_name: str, args: list[tuple[str, str]]) -> str:
        w = max(len(k) for k, _ in args)
        body = ",\n".join(f"  {k:<{w}} = {v}" for k, v in args)
        return f"{fn_name}(\n{body}\n)"

    blocks: list[str] = []
    for label, under in (("# Plan for evidence for H1", "h1"), ("# Plan for evidence for H0", "h0")):
        k_val = k1_str if under == "h1" else k0_str
        lower_tail = "TRUE" if under == "h1" else "FALSE"
        pwr = spec["target_h1"] if under == "h1" else spec["target_h0"]
        dpm = spec["dpm_h1"] if under == "h1" else spec["dpm_h0"]
        dpsd = spec["dpsd_h1"] if under == "h1" else spec["dpsd_h0"]

        if spec["is_bin"]:
            fn = "bfpwr::nbinbf01" if is_ss else "bfpwr::pbinbf01"
            args = [("k", k_val)]
            if is_ss:
                args.append(("power", f"{pwr:g}"))
            else:
                args.append(("n", str(opts.sampleSize)))
            args.extend([
                ("p0", f"{spec['null_val']:g}"),
                ("type", f'"{spec["bin_null_type"]}"'),
                ("a", f"{spec['a']:g}"),
                ("b", f"{spec['b']:g}"),
            ])
            dp = spec["dp_h1"] if under == "h1" else spec["dp_h0"]
            if dp is not None:
                args.append(("dp", f"{dp:g}"))
            else:
                da = spec["da_h1"] if under == "h1" else spec["da_h0"]
                db = spec["db_h1"] if under == "h1" else spec["db_h0"]
                args.extend([("da", f"{da:g}"), ("db", f"{db:g}")])
            if is_ss:
                args.append(("nrange", f"c({opts.minimumSampleSize}, {opts.maximumSampleSize})"))
            if under == "h0":
                args.append(("lower.tail", lower_tail))
            blocks.append(f"{label}\n{_call(fn, args)}")
        elif spec["is_t"]:
            fn = "bfpwr::ntbf01" if is_ss else "bfpwr::ptbf01"
            args = [("k", k_val)]
            if is_ss:
                args.append(("power", f"{pwr:g}"))
            else:
                args.append(("n", str(opts.sampleSize)))
            args.extend([
                ("null", f"{spec['null_val']:g}"),
                ("plocation", f"{spec['pm']:g}"),
                ("pscale", f"{spec['psd']:g}"),
                ("pdf", f"{spec['pdf']:g}"),
                ("dpm", f"{dpm:g}"),
                ("dpsd", f"{dpsd:g}"),
                ("type", f'"{spec["t_type"]}"'),
                ("alternative", f'"{alt_r}"'),
            ])
            if spec["is_ind"]:
                args.append(("nratio", f"{spec['ratio']:g}"))
            if is_ss:
                args.append(("nrange", f"c({opts.minimumSampleSize}, {opts.maximumSampleSize})"))
            if under == "h0":
                args.append(("lower.tail", lower_tail))
            blocks.append(f"{label}\n{_call(fn, args)}")
        elif spec["prior_kind"] == "moment":
            fn = "bfpwr::nnmbf01" if is_ss else "bfpwr::pnmbf01"
            args = [("k", k_val)]
            if is_ss:
                args.append(("power", f"{pwr:g}"))
            else:
                args.append(("n", str(opts.sampleSize)))
            args.extend([
                ("usd", f"{spec['usd']:.10g}"),
                ("null", f"{spec['null_val']:g}"),
                ("psd", f"{spec['psd']:.10g}"),
                ("dpm", f"{dpm:g}"),
                ("dpsd", f"{dpsd:g}"),
                ("alternative", f'"{alt_r}"'),
            ])
            if is_ss:
                args.append(("nrange", f"c({opts.minimumSampleSize}, {opts.maximumSampleSize})"))
            if under == "h0":
                args.append(("lower.tail", lower_tail))
            blocks.append(f"{label}\n{_call(fn, args)}")
        else:
            fn = "bfpwr::nbf01" if is_ss else "bfpwr::pbf01"
            args = [("k", k_val)]
            if is_ss:
                args.append(("power", f"{pwr:g}"))
            else:
                args.append(("n", str(opts.sampleSize)))
            args.extend([
                ("usd", f"{spec['usd']:.10g}"),
                ("null", f"{spec['null_val']:g}"),
                ("pm", f"{spec['pm']:g}"),
                ("psd", f"{0.0 if spec['prior_kind'] == 'point' else spec['psd']:g}"),
                ("dpm", f"{dpm:g}"),
                ("dpsd", f"{dpsd:g}"),
            ])
            if spec["prior_kind"] != "point":
                args.append(("alternative", f'"{alt_r}"'))
            if is_ss:
                args.append(("nrange", f"c({opts.minimumSampleSize}, {opts.maximumSampleSize})"))
                args.append(("analytical", "FALSE"))
            if under == "h0":
                args.append(("lower.tail", lower_tail))
            blocks.append(f"{label}\n{_call(fn, args)}")

    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# Registered NEO Analysis Entry Point
# ---------------------------------------------------------------------------


@jasp.analysis("BayesFactorDesign", options_model=BayesFactorDesignOptions)
def run_bayes_factor_design(
    data: jasp.Dataset | None,
    opts: BayesFactorDesignOptions,
) -> jasp.Report:
    report = jasp.Report()

    try:
        spec = resolve_bf_spec(opts)
        core = _compute_bfd_core(
            opts.calculationTarget,
            opts.sampleSizeBasis,
            opts.sampleSize,
            opts.minimumSampleSize,
            opts.maximumSampleSize,
            spec["is_t"],
            spec["is_bin"],
            spec["is_ind"],
            spec["t_type"],
            spec["ratio"],
            spec["usd"],
            spec["k1"],
            spec["k0"],
            spec["target_h1"],
            spec["target_h0"],
            spec["prior_kind"],
            spec["alternative"],
            spec["null_val"],
            spec["pm"],
            spec["psd"],
            spec["pdf"],
            spec["a"],
            spec["b"],
            spec["bin_null_type"],
            spec["dpm_h1"],
            spec["dpsd_h1"],
            spec["dpm_h0"],
            spec["dpsd_h0"],
            spec["dp_h1"],
            spec["dp_h0"],
            spec["da_h1"],
            spec["db_h1"],
            spec["dl_h1"],
            spec["du_h1"],
            spec["da_h0"],
            spec["db_h0"],
            spec["dl_h0"],
            spec["du_h0"],
            spec["t_range_mode"],
            spec["t_lo"],
            spec["t_hi"],
        )
    except Exception as exc:
        report.callout("bfd_error", f"Unable to compute Bayes factor design: {exc}", level="error", title="Bayes Factor Design")
        return report

    is_ss = opts.calculationTarget == "sampleSize"
    is_ind = spec["is_ind"]

    # 1. Design Summary Table (`evidence_results`)
    if opts.designSummary:
        res_notes: list[str] = []
        if is_ss:
            if not core["reached_h1"] or not core["reached_h0"]:
                res_notes.append(
                    f"Target probability was not reached within the selected sample-size range "
                    f"[{opts.minimumSampleSize}, {opts.maximumSampleSize}]."
                )
            elif opts.sampleSizeBasis == "eachHypothesis" and core["combined_n"] is not None:
                res_notes.append(
                    f"To satisfy both design priors simultaneously, a sample size of N = {core['combined_n']} is required."
                )

        if is_ind:
            n_cols = [
                jasp.TableColumn(key="n1", label="N₁", type="int", overtitle="Computed" if is_ss else "User Defined"),
                jasp.TableColumn(key="n2", label="N₂", type="int", overtitle="Computed" if is_ss else "User Defined"),
            ]
        else:
            n_cols = [
                jasp.TableColumn(key="n", label="N", type="int", overtitle="Computed" if is_ss else "User Defined"),
            ]

        cols = [
            jasp.TableColumn(key="under", label="Design Prior", type="string"),
            jasp.TableColumn(key="evidenceThreshold", label="Evidence Threshold", type="string", overtitle="User Defined"),
        ]
        if is_ss:
            cols.append(jasp.TableColumn(key="targetProbability", label="Target Probability", type="number", overtitle="User Defined"))
            cols.extend(n_cols)
            cols.append(jasp.TableColumn(key="probability", label="Achieved Probability", type="number", overtitle="Computed"))
        else:
            cols.extend(n_cols)
            cols.append(jasp.TableColumn(key="probability", label="Achieved Probability", type="number", overtitle="Computed"))

        def _make_row(under_lbl: str, thresh_lbl: str, target_p: float, n_val: int | None, n2_val: int | None, achieved: float | None) -> dict[str, Any]:
            r: dict[str, Any] = {"under": under_lbl, "evidenceThreshold": thresh_lbl, "probability": achieved}
            if is_ss:
                r["targetProbability"] = target_p
            if is_ind:
                r["n1"] = n_val
                r["n2"] = n2_val
            else:
                r["n"] = n_val
            return r

        rows: list[dict[str, Any]] = []
        if not is_ss or opts.sampleSizeBasis in ("eachHypothesis", "bothHypotheses", "alternativeHypothesis"):
            rows.append(
                _make_row(
                    "Under H₁",
                    evidence_threshold_label(spec["thresh_h1"], "h1"),
                    spec["target_h1"],
                    core["n_h1"],
                    core["n2_h1"],
                    core["outcome_h1"]["alternative"] if core["outcome_h1"] else None,
                )
            )
        if not is_ss or opts.sampleSizeBasis in ("eachHypothesis", "bothHypotheses", "nullHypothesis"):
            rows.append(
                _make_row(
                    "Under H₀",
                    evidence_threshold_label(spec["thresh_h0"], "h0"),
                    spec["target_h0"],
                    core["n_h0"],
                    core["n2_h0"],
                    core["outcome_h0"]["null"] if core["outcome_h0"] else None,
                )
            )

        report.table(
            "evidence_results",
            title="Bayes Factor Design",
            columns=cols,
            rows=rows,
            footnotes=make_footnotes(res_notes),
        )

    # 2. Evidence Probabilities Table (`evidence_design_outcome`)
    if opts.evidenceProbabilities:
        o1 = core["outcome_h1"]
        o0 = core["outcome_h0"]
        out_rows = [
            {
                "under": "Under H₁",
                "null": o1["null"] if o1 else None,
                "undecided": o1["undecided"] if o1 else None,
                "alternative": o1["alternative"] if o1 else None,
            },
            {
                "under": "Under H₀",
                "null": o0["null"] if o0 else None,
                "undecided": o0["undecided"] if o0 else None,
                "alternative": o0["alternative"] if o0 else None,
            },
        ]
        n_desc = (
            f"N = {opts.sampleSize}"
            if not is_ss
            else (f"N = {core['n_h1']} (H₁) and N = {core['n_h0']} (H₀)" if core["n_h1"] != core["n_h0"] else f"N = {core['n_h1']}")
        )
        report.table(
            "evidence_design_outcome",
            title="Bayes Factor Evidence Probabilities",
            columns=[
                jasp.TableColumn(key="under", label="Design Prior", type="string"),
                jasp.TableColumn(key="null", label="Evidence for H₀", type="number"),
                jasp.TableColumn(key="undecided", label="Inconclusive", type="number"),
                jasp.TableColumn(key="alternative", label="Evidence for H₁", type="number"),
            ],
            rows=out_rows,
            footnotes=make_footnotes(
                [f"Probabilities are evaluated at the selected fixed-design sample size: {n_desc}. Rows use the corresponding design prior under H₁ or H₀."]
            ),
        )

    # 3. Design Specification Table (`evidence_priors`)
    if opts.designSpecification:
        emit_priors_table("evidence_priors", opts, spec, report)

    # 4. Explanatory text & Report
    if opts.explanatoryText:
        report.text(
            "evidence_explanation",
            (
                "Bayes factor design analysis evaluates the probability of obtaining compelling evidence "
                f"for H₁ ({evidence_threshold_label(spec['thresh_h1'], 'h1')}), compelling evidence for H₀ "
                f"({evidence_threshold_label(spec['thresh_h0'], 'h0')}), or inconclusive evidence under "
                "specified design priors."
            ),
            title="Explanation",
        )

    if opts.generateReport:
        report.text(
            "evidence_report",
            _build_bfd_report_text(opts, spec, core),
            title="Report",
        )

    # 5. Prior distribution plots
    emit_prior_plots("evidence", opts, spec, report)

    # 6. Evidence Probabilities by Effect Size Plot
    if opts.evidenceProbabilitiesByEffectSize:
        n_for_curve = core["n_h1"] or core["n_h0"] or opts.sampleSize
        es_curve = _compute_bfd_effect_curve(
            int(n_for_curve),
            opts.curvePoints,
            spec["is_t"],
            spec["is_bin"],
            spec["t_type"],
            spec["ratio"],
            spec["usd"],
            spec["k1"],
            spec["k0"],
            spec["prior_kind"],
            spec["alternative"],
            spec["null_val"],
            spec["pm"],
            spec["psd"],
            spec["pdf"],
            spec["a"],
            spec["b"],
            spec["bin_null_type"],
            spec["dpm_h1"],
            spec["dpm_h0"],
            spec["t_range_mode"],
            spec["t_lo"],
            spec["t_hi"],
        )
        x_title = "True proportion (p)" if spec["is_bin"] else ("True effect size (δ)" if spec["is_t"] else "True parameter (θ)")
        chart_es = _build_evidence_curve_chart(
            es_curve["x"],
            es_curve["p_h1"],
            es_curve["p_h0"],
            es_curve["p_indec"],
            x_title=x_title,
            log_x=False,
            opts=opts,
            ref_x=spec["dpm_h1"],
        )
        report.plot(
            "evidence_by_effect_size_plot",
            "Evidence Probabilities by Effect Size",
            chart_es,
            width=opts.plotWidth,
            height=opts.plotHeight,
        )

    # 7. Evidence Probabilities by Sample Size Plot
    if opts.evidenceProbabilitiesBySampleSize:
        n_ref = max(core["n_h1"] or opts.sampleSize, core["n_h0"] or opts.sampleSize, 20)
        n_lo = max(2, opts.minimumSampleSize if is_ss else max(2, min(10, n_ref // 5)))
        n_hi = min(opts.maximumSampleSize, max(n_ref * 2, n_lo + 20)) if is_ss else max(n_ref * 2, 50)
        n_curve = _compute_bfd_sample_size_curve(
            int(n_lo),
            int(n_hi),
            opts.curvePoints,
            opts.logSampleSizeAxis,
            spec["is_t"],
            spec["is_bin"],
            spec["t_type"],
            spec["ratio"],
            spec["usd"],
            spec["k1"],
            spec["k0"],
            spec["prior_kind"],
            spec["alternative"],
            spec["null_val"],
            spec["pm"],
            spec["psd"],
            spec["pdf"],
            spec["a"],
            spec["b"],
            spec["bin_null_type"],
            spec["dpm_h1"],
            spec["dpsd_h1"],
            spec["dpm_h0"],
            spec["dpsd_h0"],
            spec["dp_h1"],
            spec["dp_h0"],
            spec["da_h1"],
            spec["db_h1"],
            spec["dl_h1"],
            spec["du_h1"],
            spec["da_h0"],
            spec["db_h0"],
            spec["dl_h0"],
            spec["du_h0"],
            spec["t_range_mode"],
            spec["t_lo"],
            spec["t_hi"],
        )
        x_title = "Sample size per group (N₁)" if is_ind else "Sample size (N)"
        if opts.combineH1H0Figures:
            chart_n = _build_combined_sample_size_chart(
                n_curve, x_title=x_title, log_x=opts.logSampleSizeAxis, opts=opts
            )
            report.plot(
                "evidence_by_sample_size_combined_plot",
                "Evidence Probabilities by Sample Size",
                chart_n,
                width=opts.plotWidth,
                height=opts.plotHeight,
            )
        else:
            c1 = _build_evidence_curve_chart(
                [float(v) for v in n_curve["n"]],
                n_curve["h1_alt"],
                n_curve["h1_null"],
                n_curve["h1_indec"],
                x_title=x_title,
                log_x=opts.logSampleSizeAxis,
                opts=opts,
                ref_x=float(core["n_h1"]) if core["n_h1"] is not None else None,
            )
            c0 = _build_evidence_curve_chart(
                [float(v) for v in n_curve["n"]],
                n_curve["h0_alt"],
                n_curve["h0_null"],
                n_curve["h0_indec"],
                x_title=x_title,
                log_x=opts.logSampleSizeAxis,
                opts=opts,
                ref_x=float(core["n_h0"]) if core["n_h0"] is not None else None,
            )
            report.plot(
                "evidence_by_sample_size_h1_plot",
                "Evidence Probabilities by Sample Size (Design Prior under H₁)",
                c1,
                width=opts.plotWidth,
                height=opts.plotHeight,
            )
            report.plot(
                "evidence_by_sample_size_h0_plot",
                "Evidence Probabilities by Sample Size (Design Prior under H₀)",
                c0,
                width=opts.plotWidth,
                height=opts.plotHeight,
            )

    # 8. Observed Data Analysis
    emit_observed_analysis("evidence", data, opts, spec, report)

    # 9. Reproducible R Code
    if opts.generateRCode:
        report.code(
            "evidence_r_code",
            _build_bfd_r_code(opts, spec),
            language="r",
            title="R Code",
        )

    return report
