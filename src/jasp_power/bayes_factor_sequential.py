"""Bayes Factor Sequential Design (`BayesFactorSequentialDesign`) matching Classic JASP / `bfpwr`."""

from __future__ import annotations

import math
from typing import Any, Literal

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
    _schedule_from_max_n,
    pbf01seq,
    ptbf01seq,
    search_sequential_max_n,
)
from ._common import (
    CITATIONS,
    coerce_bool,
    coerce_float,
    coerce_int,
    coerce_str,
    format_bf_value,
    format_num,
    format_prob,
    make_footnotes,
    parse_number_csv,
    resolve_jasp_palette,
    vl_legend,
)

LookScheduleType = Literal["even", "increase", "custom"]
SearchStrategyType = Literal["adaptive", "exhaustive"]
IntegrationMethodType = Literal["lpmvnorm", "pmvnorm"]


class BayesFactorSequentialDesignOptions(BaseBayesFactorOptions):
    lookScheduleType: LookScheduleType = "even"
    numberOfLooks: int = 5
    firstInformationFraction: float = 0.2
    initialSampleSize: int = 20
    sampleSizeIncreasePerLook: int = 20
    maximumSampleSize: int = 100
    sampleSizeSchedule: str = "20, 40, 60, 80, 100"
    sampleSizeScheduleGroup2: str = "20, 40, 60, 80, 100"
    informationFractionSchedule: str = "0.2, 0.4, 0.6, 0.8, 1"
    lowerSearchBoundForMaximumSampleSize: int = 20
    upperSearchBoundForMaximumSampleSize: int = 10000
    sampleSizeSearchStrategy: SearchStrategyType = "adaptive"

    exactIntegrationOverAllRegions: bool = False
    integrationMethod: IntegrationMethodType = "lpmvnorm"
    integrationGridPoints: int = 10000
    integrationAbsoluteTolerance: float = 1e-6
    integrationRelativeTolerance: float = 0.0
    integrationMaximumPoints: int = 25000

    sampleSizeSummary: bool = True
    cumulativeEvidenceProbabilities: bool = False
    incrementalStoppingProbabilities: bool = False
    stoppingBoundariesTable: bool = False
    cumulativeEvidenceProbabilitiesPlot: bool = False
    stoppingBoundariesPlot: bool = False

    @field_validator(
        "lookScheduleType",
        "sampleSizeSchedule",
        "sampleSizeScheduleGroup2",
        "informationFractionSchedule",
        "sampleSizeSearchStrategy",
        "integrationMethod",
        mode="before",
    )
    @classmethod
    def _v_bfsd_str(cls, v: Any) -> str:
        return coerce_str(v)

    @field_validator(
        "firstInformationFraction",
        "integrationAbsoluteTolerance",
        "integrationRelativeTolerance",
        mode="before",
    )
    @classmethod
    def _v_bfsd_float(cls, v: Any) -> float:
        return coerce_float(v)

    @field_validator(
        "numberOfLooks",
        "initialSampleSize",
        "sampleSizeIncreasePerLook",
        "maximumSampleSize",
        "lowerSearchBoundForMaximumSampleSize",
        "upperSearchBoundForMaximumSampleSize",
        "integrationGridPoints",
        "integrationMaximumPoints",
        mode="before",
    )
    @classmethod
    def _v_bfsd_int(cls, v: Any) -> int:
        return coerce_int(v)

    @field_validator(
        "exactIntegrationOverAllRegions",
        "sampleSizeSummary",
        "cumulativeEvidenceProbabilities",
        "incrementalStoppingProbabilities",
        "stoppingBoundariesTable",
        "cumulativeEvidenceProbabilitiesPlot",
        "stoppingBoundariesPlot",
        mode="before",
    )
    @classmethod
    def _v_bfsd_bool(cls, v: Any) -> bool:
        return coerce_bool(v)


# ---------------------------------------------------------------------------
# Schedule Helpers & Granular Cached Compute Step
# ---------------------------------------------------------------------------


def _build_fixed_schedule(
    look_type: str,
    number_of_looks: int,
    initial_n: int,
    increase_n: int,
    max_n: int,
    schedule_str: str,
    schedule_g2_str: str,
    is_ind: bool,
    ratio: float,
) -> tuple[list[int], list[int] | None]:
    if look_type == "custom":
        n1 = [int(round(x)) for x in parse_number_csv(schedule_str, "sampleSizeSchedule")]
        if not n1:
            raise ValueError("The custom sample size schedule must contain at least one look.")
        if any(v < 2 for v in n1):
            raise ValueError("All sample sizes in the custom schedule must be at least 2.")
        if any(n1[i] <= n1[i - 1] for i in range(1, len(n1))):
            raise ValueError("The custom sample size schedule must be strictly increasing.")
        if is_ind and schedule_g2_str.strip():
            n2 = [int(round(x)) for x in parse_number_csv(schedule_g2_str, "sampleSizeScheduleGroup2")]
            if len(n2) == len(n1) and all(v >= 2 for v in n2):
                return n1, n2
        n2_auto = [max(2, int(math.ceil(v * ratio))) for v in n1] if is_ind else None
        return n1, n2_auto

    if look_type == "increase":
        if initial_n < 2:
            raise ValueError("Initial sample size must be at least 2.")
        if increase_n < 1:
            raise ValueError("Sample size increase per look must be at least 1.")
        if initial_n > max_n:
            raise ValueError("The sample size at the first look must be <= maximum sample size.")
        n1 = list(range(initial_n, max_n + 1, increase_n))
        if n1[-1] != max_n:
            n1.append(max_n)
    else:
        if initial_n < 2 or max_n < initial_n:
            raise ValueError("Initial sample size must be >= 2 and <= maximum sample size.")
        if number_of_looks < 1:
            raise ValueError("Number of looks must be at least 1.")
        if number_of_looks == 1:
            n1 = [max_n]
        else:
            if initial_n == max_n:
                raise ValueError("More than one look requires maximum sample size > first-look sample size.")
            raw = [int(round(v)) for v in np.linspace(initial_n, max_n, number_of_looks)]
            n1 = sorted(set(raw))
            if len(n1) != number_of_looks:
                raise ValueError("The number of looks is too large for the selected first-look and maximum sample sizes.")

    n2_out = [max(2, int(math.ceil(v * ratio))) for v in n1] if is_ind else None
    return n1, n2_out


def _build_search_timing(
    look_type: str,
    number_of_looks: int,
    first_frac: float,
    frac_str: str,
) -> list[float]:
    if look_type == "custom":
        fracs = parse_number_csv(frac_str, "informationFractionSchedule")
        if not fracs:
            raise ValueError("Information fraction schedule must not be empty.")
        if any(f <= 0.0 or f > 1.0 for f in fracs) or any(fracs[i] <= fracs[i - 1] for i in range(1, len(fracs))):
            raise ValueError("Information fractions must be strictly increasing in (0, 1].")
        if abs(fracs[-1] - 1.0) > 1e-6:
            raise ValueError("The final information fraction must equal 1.")
        fracs[-1] = 1.0
        return fracs
    if number_of_looks < 1:
        raise ValueError("Number of looks must be at least 1.")
    if number_of_looks == 1:
        return [1.0]
    if not (0.0 < first_frac < 1.0):
        raise ValueError("First information fraction must be strictly between 0 and 1.")
    vals = np.linspace(first_frac, 1.0, number_of_looks).tolist()
    vals[-1] = 1.0
    return vals


def _eval_seq_for_schedule(
    n1_seq: list[int],
    n2_seq: list[int] | None,
    *,
    is_t: bool,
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
    dpm: float,
    dpsd: float,
    strict: bool,
    t_range_mode: str,
    t_lo: float,
    t_hi: float,
) -> dict[str, Any]:
    if is_t:
        return ptbf01seq(
            k1=k1,
            k0=k0,
            n_seq=n1_seq,
            n2_seq=n2_seq,
            null=null_val,
            plocation=pm,
            pscale=psd,
            pdf=pdf,
            dpm=dpm,
            dpsd=dpsd,
            test_type=t_type,
            ratio=ratio,
            alternative=alternative,
            strict=strict,
            t_range_mode=t_range_mode,
            t_lo=t_lo,
            t_hi=t_hi,
        )
    return pbf01seq(
        k1=k1,
        k0=k0,
        n_seq=n1_seq,
        usd=usd,
        null=null_val,
        pm=pm,
        psd=psd,
        dpm=dpm,
        dpsd=dpsd,
        prior_type=prior_kind,
        alternative=alternative,
        strict=strict,
    )


@jasp.step(cache="auto")
def _compute_bfsd_core(
    calculation_target: str,
    sample_size_basis: str,
    look_schedule_type: str,
    number_of_looks: int,
    first_info_fraction: float,
    initial_n: int,
    increase_n: int,
    max_n: int,
    schedule_str: str,
    schedule_g2_str: str,
    frac_str: str,
    lower_bound: int,
    upper_bound: int,
    search_strategy: str,
    strict: bool,
    is_t: bool,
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
    dpm_h1: float,
    dpsd_h1: float,
    dpm_h0: float,
    dpsd_h0: float,
    t_range_mode: str,
    t_lo: float,
    t_hi: float,
) -> dict[str, Any]:
    """Granular cached sequential BF design solver (depends ONLY on statistical & schedule options)."""
    common = dict(
        is_t=is_t, t_type=t_type, ratio=ratio, usd=usd, k1=k1, k0=k0,
        prior_kind=prior_kind, alternative=alternative, null_val=null_val,
        pm=pm, psd=psd, pdf=pdf, strict=strict,
        t_range_mode=t_range_mode, t_lo=t_lo, t_hi=t_hi,
    )

    if calculation_target == "evidenceProbability":
        n1_seq, n2_seq = _build_fixed_schedule(
            look_schedule_type, number_of_looks, initial_n, increase_n, max_n,
            schedule_str, schedule_g2_str, is_ind, ratio,
        )
        res_h1 = _eval_seq_for_schedule(n1_seq, n2_seq, dpm=dpm_h1, dpsd=dpsd_h1, **common)
        res_h0 = _eval_seq_for_schedule(n1_seq, n2_seq, dpm=dpm_h0, dpsd=dpsd_h0, **common)
        return {
            "mode": "evidenceProbability",
            "n1_seq_h1": n1_seq,
            "n2_seq_h1": n2_seq,
            "n1_seq_h0": n1_seq,
            "n2_seq_h0": n2_seq,
            "max_n_h1": n1_seq[-1],
            "max_n_h0": n1_seq[-1],
            "res_h1": res_h1,
            "res_h0": res_h0,
            "reached_h1": True,
            "reached_h0": True,
        }

    # calculationTarget == "sampleSize"
    lo_b = max(2, int(lower_bound))
    if look_schedule_type == "increase":
        lo_b = max(lo_b, max(2, int(initial_n)))
    hi_b = int(upper_bound)
    if hi_b < lo_b:
        raise ValueError("Upper search bound for maximum sample size must be >= lower search bound.")

    if look_schedule_type == "increase":
        if increase_n < 1:
            raise ValueError("Sample size increase per look must be at least 1.")
        # Step grid: initial_n + m * increase_n in [lo_b, hi_b]
        n0 = max(2, int(initial_n))
        m_lo = max(0, int(math.ceil((lo_b - n0) / increase_n)))
        m_hi = max(m_lo, int(math.floor((hi_b - n0) / increase_n)))

        def _sched_from_m(m_idx: int) -> tuple[list[int], list[int] | None]:
            nm = n0 + m_idx * increase_n
            n1 = list(range(n0, nm + 1, increase_n))
            n2 = [max(2, int(math.ceil(v * ratio))) for v in n1] if is_ind else None
            return n1, n2

        def _search_inc(under: str, target_p: float) -> tuple[int | None, list[int] | None, list[int] | None]:
            dpm = dpm_h1 if under == "h1" else dpm_h0
            dpsd = dpsd_h1 if under == "h1" else dpsd_h0
            key = "cumpH1" if under == "h1" else "cumpH0"
            m_star = search_sequential_max_n(
                lambda m_plus2: _eval_seq_for_schedule(
                    *_sched_from_m(m_plus2 - 2), dpm=dpm, dpsd=dpsd, **common
                )[key][-1],
                target_p,
                m_lo + 2,
                m_hi + 2,
                strategy=search_strategy,
            )
            if m_star is None:
                return None, None, None
            n1, n2 = _sched_from_m(m_star - 2)
            return n1[-1], n1, n2

        need_h1 = sample_size_basis in ("eachHypothesis", "bothHypotheses", "alternativeHypothesis")
        need_h0 = sample_size_basis in ("eachHypothesis", "bothHypotheses", "nullHypothesis")
        max_h1, seq1_h1, seq2_h1 = _search_inc("h1", target_h1) if need_h1 else (None, None, None)
        max_h0, seq1_h0, seq2_h0 = _search_inc("h0", target_h0) if need_h0 else (None, None, None)
    else:
        timing = _build_search_timing(look_schedule_type, number_of_looks, first_info_fraction, frac_str)

        def _sched_from_n(nm: int) -> tuple[list[int], list[int] | None]:
            n1 = _schedule_from_max_n(nm, timing, min_n=2)
            n2 = [max(2, int(math.ceil(v * ratio))) for v in n1] if is_ind else None
            return n1, n2

        def _search_timing(under: str, target_p: float) -> tuple[int | None, list[int] | None, list[int] | None]:
            dpm = dpm_h1 if under == "h1" else dpm_h0
            dpsd = dpsd_h1 if under == "h1" else dpsd_h0
            key = "cumpH1" if under == "h1" else "cumpH0"
            n_star = search_sequential_max_n(
                lambda nm: _eval_seq_for_schedule(*_sched_from_n(nm), dpm=dpm, dpsd=dpsd, **common)[key][-1],
                target_p,
                lo_b,
                hi_b,
                strategy=search_strategy,
            )
            if n_star is None:
                return None, None, None
            n1, n2 = _sched_from_n(n_star)
            return n1[-1], n1, n2

        need_h1 = sample_size_basis in ("eachHypothesis", "bothHypotheses", "alternativeHypothesis")
        need_h0 = sample_size_basis in ("eachHypothesis", "bothHypotheses", "nullHypothesis")
        max_h1, seq1_h1, seq2_h1 = _search_timing("h1", target_h1) if need_h1 else (None, None, None)
        max_h0, seq1_h0, seq2_h0 = _search_timing("h0", target_h0) if need_h0 else (None, None, None)

    reached_h1 = (max_h1 is not None) if need_h1 else True
    reached_h0 = (max_h0 is not None) if need_h0 else True

    if sample_size_basis == "bothHypotheses":
        if max_h1 is not None and max_h0 is not None:
            if max_h1 >= max_h0:
                seq1_use, seq2_use, m_use = seq1_h1, seq2_h1, max_h1
            else:
                seq1_use, seq2_use, m_use = seq1_h0, seq2_h0, max_h0
            seq1_h1, seq2_h1, max_h1 = seq1_use, seq2_use, m_use
            seq1_h0, seq2_h0, max_h0 = seq1_use, seq2_use, m_use
        else:
            # Target not reached for at least one hypothesis
            pass
    elif sample_size_basis == "alternativeHypothesis":
        seq1_h0, seq2_h0, max_h0 = seq1_h1, seq2_h1, max_h1
    elif sample_size_basis == "nullHypothesis":
        seq1_h1, seq2_h1, max_h1 = seq1_h0, seq2_h0, max_h0

    res_h1 = _eval_seq_for_schedule(seq1_h1, seq2_h1, dpm=dpm_h1, dpsd=dpsd_h1, **common) if seq1_h1 is not None else None
    res_h0 = _eval_seq_for_schedule(seq1_h0, seq2_h0, dpm=dpm_h0, dpsd=dpsd_h0, **common) if seq1_h0 is not None else None

    return {
        "mode": "sampleSize",
        "n1_seq_h1": seq1_h1,
        "n2_seq_h1": seq2_h1,
        "n1_seq_h0": seq1_h0,
        "n2_seq_h0": seq2_h0,
        "max_n_h1": max_h1,
        "max_n_h0": max_h0,
        "res_h1": res_h1,
        "res_h0": res_h0,
        "reached_h1": reached_h1,
        "reached_h0": reached_h0,
    }


# ---------------------------------------------------------------------------
# Sequential VL6 Plot Builders
# ---------------------------------------------------------------------------


def _build_cumulative_seq_plot(
    n_seq: list[int],
    res: dict[str, Any],
    opts: BayesFactorSequentialDesignOptions,
    is_ind: bool,
) -> alt.LayerChart:
    cats = ["Evidence for H₁", "Inconclusive", "Evidence for H₀"]
    x_title = "Sample size per group (N₁)" if is_ind else "Sample size (N)"
    rows: list[dict[str, Any]] = []
    for nv, p1, pi, p0 in zip(n_seq, res["cumpH1"], res["cumpIndec"], res["cumpH0"]):
        rows.append({"n": float(nv), "prob": float(p1), "outcome": cats[0]})
        rows.append({"n": float(nv), "prob": float(pi), "outcome": cats[1]})
        rows.append({"n": float(nv), "prob": float(p0), "outcome": cats[2]})

    df = pl.DataFrame(rows)
    colors = resolve_jasp_palette(opts.colorPalette, 3)
    legend = vl_legend(opts.legendPosition, title="Outcome")
    x_dom = [min(n_seq), max(n_seq) if len(n_seq) > 1 else min(n_seq) + 1]
    x_scale = alt.Scale(domain=x_dom, nice=False)
    y_scale = alt.Scale(domain=[0.0, 1.0], nice=False)
    y_axis = alt.Axis(format="%")
    color_enc = alt.Color("outcome:N", title="Outcome", scale=alt.Scale(domain=cats, range=colors), legend=legend)

    lines = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.2, clip=True)
        .encode(
            x=alt.X("n:Q", title=x_title, scale=x_scale),
            y=alt.Y("prob:Q", title="Cumulative probability", scale=y_scale, axis=y_axis),
            color=color_enc,
        )
    )
    pts = (
        alt.Chart(df)
        .mark_point(filled=True, size=60, clip=True)
        .encode(
            x=alt.X("n:Q", title=x_title, scale=x_scale),
            y=alt.Y("prob:Q", title="Cumulative probability", scale=y_scale, axis=y_axis),
            color=color_enc,
            tooltip=[
                alt.Tooltip("outcome:N", title="Outcome"),
                alt.Tooltip("n:Q", format=".0f", title=x_title),
                alt.Tooltip("prob:Q", format=".3f", title="Cumulative probability"),
            ],
        )
    )
    return (
        alt.layer(lines, pts)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=opts.plotWidth, height=opts.plotHeight)
    )


def _build_combined_cumulative_seq_plot(
    n_seq_h1: list[int],
    res_h1: dict[str, Any],
    n_seq_h0: list[int],
    res_h0: dict[str, Any],
    opts: BayesFactorSequentialDesignOptions,
    is_ind: bool,
) -> alt.LayerChart:
    cats = ["Evidence for H₁", "Inconclusive", "Evidence for H₀"]
    x_title = "Sample size per group (N₁)" if is_ind else "Sample size (N)"
    rows: list[dict[str, Any]] = []
    for nv, p1, pi, p0 in zip(n_seq_h1, res_h1["cumpH1"], res_h1["cumpIndec"], res_h1["cumpH0"]):
        rows.append({"n": float(nv), "prob": float(p1), "outcome": cats[0], "under": "Under H₁"})
        rows.append({"n": float(nv), "prob": float(pi), "outcome": cats[1], "under": "Under H₁"})
        rows.append({"n": float(nv), "prob": float(p0), "outcome": cats[2], "under": "Under H₁"})
    for nv, p1, pi, p0 in zip(n_seq_h0, res_h0["cumpH1"], res_h0["cumpIndec"], res_h0["cumpH0"]):
        rows.append({"n": float(nv), "prob": float(p1), "outcome": cats[0], "under": "Under H₀"})
        rows.append({"n": float(nv), "prob": float(pi), "outcome": cats[1], "under": "Under H₀"})
        rows.append({"n": float(nv), "prob": float(p0), "outcome": cats[2], "under": "Under H₀"})

    all_n = n_seq_h1 + n_seq_h0
    df = pl.DataFrame(rows)
    colors = resolve_jasp_palette(opts.colorPalette, 3)
    x_scale = alt.Scale(domain=[min(all_n), max(all_n) if max(all_n) > min(all_n) else min(all_n) + 1], nice=False)
    y_scale = alt.Scale(domain=[0.0, 1.0], nice=False)
    y_axis = alt.Axis(format="%")
    color_enc = alt.Color(
        "outcome:N",
        title="Outcome",
        scale=alt.Scale(domain=cats, range=colors),
        legend=vl_legend(opts.legendPosition, title="Outcome"),
    )
    dash_enc = alt.StrokeDash(
        "under:N",
        title="Design Prior",
        scale=alt.Scale(domain=["Under H₁", "Under H₀"], range=[[1, 0], [6, 4]]),
        legend=vl_legend(opts.legendPosition, title="Design Prior"),
    )

    lines = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.2, clip=True)
        .encode(
            x=alt.X("n:Q", title=x_title, scale=x_scale),
            y=alt.Y("prob:Q", title="Cumulative probability", scale=y_scale, axis=y_axis),
            color=color_enc,
            strokeDash=dash_enc,
        )
    )
    pts = (
        alt.Chart(df)
        .mark_point(filled=True, size=55, clip=True)
        .encode(
            x=alt.X("n:Q", title=x_title, scale=x_scale),
            y=alt.Y("prob:Q", title="Cumulative probability", scale=y_scale, axis=y_axis),
            color=color_enc,
            tooltip=[
                alt.Tooltip("under:N", title="Design Prior"),
                alt.Tooltip("outcome:N", title="Outcome"),
                alt.Tooltip("n:Q", format=".0f", title=x_title),
                alt.Tooltip("prob:Q", format=".3f", title="Cumulative probability"),
            ],
        )
    )
    return (
        alt.layer(lines, pts)
        .resolve_scale(color="shared", strokeDash="shared")
        .resolve_legend(color="shared", strokeDash="shared")
        .properties(width=opts.plotWidth, height=opts.plotHeight)
    )


def _build_stopping_boundaries_seq_plot(
    n_seq: list[int],
    bounds: list[dict[str, float | None]],
    spec: dict[str, Any],
    opts: BayesFactorSequentialDesignOptions,
) -> alt.LayerChart | None:
    """Build Stopping Boundaries plot ordering upper boundaries before lower boundaries."""
    x_title = "Sample size per group (N₁)" if spec["is_ind"] else "Sample size (N)"
    y_title = "t" if spec["is_t"] else "z"

    # Ordered labels: upper boundaries come first, then lower boundaries (matches Classic JASP test!)
    ordered_specs = [
        ("h1Upper", "(H₁, Upper)"),
        ("h0Upper", "(H₀, Upper)"),
        ("h1Lower", "(H₁, Lower)"),
        ("h0Lower", "(H₀, Lower)"),
    ]
    rows: list[dict[str, Any]] = []
    present_labels: list[str] = []
    for key, lbl in ordered_specs:
        any_here = False
        for nv, bnd in zip(n_seq, bounds):
            v = bnd.get(key)
            if v is not None and math.isfinite(v):
                rows.append({"n": float(nv), "stat": float(v), "boundary": lbl})
                any_here = True
        if any_here:
            present_labels.append(lbl)

    if not rows:
        return None

    df = pl.DataFrame(rows)
    colors = resolve_jasp_palette(opts.colorPalette, len(present_labels))
    legend = vl_legend(opts.legendPosition, title="Boundary")
    stat_vals = [r["stat"] for r in rows] + [0.0]
    y_lo, y_hi = min(stat_vals), max(stat_vals)
    pad = max((y_hi - y_lo) * 0.08, 0.25)

    x_scale = alt.Scale(domain=[min(n_seq), max(n_seq) if len(n_seq) > 1 else min(n_seq) + 1], nice=False)
    y_scale = alt.Scale(domain=[y_lo - pad, y_hi + pad], nice=True)
    color_enc = alt.Color(
        "boundary:N",
        title="Boundary",
        scale=alt.Scale(domain=present_labels, range=colors),
        legend=legend,
    )

    zero_rule = (
        alt.Chart(pl.DataFrame([{"y": 0.0}]))
        .mark_rule(strokeDash=[3, 3], strokeWidth=1.0, opacity=0.6, clip=True)
        .encode(y=alt.Y("y:Q", title=y_title, scale=y_scale))
    )
    lines = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.2, clip=True)
        .encode(
            x=alt.X("n:Q", title=x_title, scale=x_scale),
            y=alt.Y("stat:Q", title=y_title, scale=y_scale),
            color=color_enc,
        )
    )
    pts = (
        alt.Chart(df)
        .mark_point(filled=True, size=60, clip=True)
        .encode(
            x=alt.X("n:Q", title=x_title, scale=x_scale),
            y=alt.Y("stat:Q", title=y_title, scale=y_scale),
            color=color_enc,
            tooltip=[
                alt.Tooltip("boundary:N", title="Boundary"),
                alt.Tooltip("n:Q", format=".0f", title=x_title),
                alt.Tooltip("stat:Q", format=".3f", title=y_title),
            ],
        )
    )
    return (
        alt.layer(zero_rule, lines, pts)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=opts.plotWidth, height=opts.plotHeight)
    )


# ---------------------------------------------------------------------------
# Report Text & R Code Generation
# ---------------------------------------------------------------------------


def _build_bfsd_report_text(
    opts: BayesFactorSequentialDesignOptions,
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

    p1 = format_prob(core["res_h1"]["cumpH1"][-1], 3, latex=latex) if core["res_h1"] else "NA"
    p0 = format_prob(core["res_h0"]["cumpH0"][-1], 3, latex=latex) if core["res_h0"] else "NA"
    m1 = format_num(core["res_h1"]["meanN"], 1) if core["res_h1"] else "NA"
    m0 = format_num(core["res_h0"]["meanN"], 1) if core["res_h0"] else "NA"

    return (
        f"We conducted a sequential Bayes factor design analysis using {opts.statisticalTest}. "
        f"For the analysis prior under {h1_sym}, we specified {ps['analysis_h1']} "
        f"[analysis prior justification], tested against {ps['analysis_h0']} under {h0_sym}. "
        f"For the design priors, we specified {ps['design_h1']} under {h1_sym} and {ps['design_h0']} under {h0_sym} "
        f"[design prior justification].\n\n"
        f"With stopping thresholds {bf10_sym} ≥ {t1} and {bf01_sym} ≥ {t0}, the sequential design achieves "
        f"cumulative probability {p1} under {h1_sym} (maximum N = {core['max_n_h1']}, mean N = {m1}) and "
        f"cumulative probability {p0} under {h0_sym} (maximum N = {core['max_n_h0']}, mean N = {m0})."
    )


def _build_bfsd_r_code(
    opts: BayesFactorSequentialDesignOptions,
    spec: dict[str, Any],
    core: dict[str, Any],
) -> str:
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
        dpm = spec["dpm_h1"] if under == "h1" else spec["dpm_h0"]
        dpsd = spec["dpsd_h1"] if under == "h1" else spec["dpsd_h0"]
        pwr = spec["target_h1"] if under == "h1" else spec["target_h0"]
        n_seq = core["n1_seq_h1"] if under == "h1" else core["n1_seq_h0"]
        n_vec = "c(" + ", ".join(str(x) for x in (n_seq or [opts.initialSampleSize, opts.maximumSampleSize])) + ")"

        if spec["is_t"]:
            fn = "bfpwr::ntbf01seq" if is_ss else "bfpwr::ptbf01seq"
            args = [("k1", k1_str), ("k0", k0_str)]
            if is_ss:
                args.extend([
                    ("power", f"{pwr:g}"),
                    ("target", '"H1"' if under == "h1" else '"H0"'),
                    ("nrange", f"c({opts.lowerSearchBoundForMaximumSampleSize}, {opts.upperSearchBoundForMaximumSampleSize})"),
                ])
            else:
                args.append(("n", n_vec))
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
            blocks.append(f"{label}\n{_call(fn, args)}")
        else:
            fn = "bfpwr::nbf01seq" if is_ss else "bfpwr::pbf01seq"
            args = [("k1", k1_str), ("k0", k0_str)]
            if is_ss:
                args.extend([
                    ("power", f"{pwr:g}"),
                    ("usd", f"{spec['usd']:.10g}"),
                    ("target", '"H1"' if under == "h1" else '"H0"'),
                    ("nrange", f"c({opts.lowerSearchBoundForMaximumSampleSize}, {opts.upperSearchBoundForMaximumSampleSize})"),
                ])
            else:
                args.extend([("se", f"{spec['usd']:.10g} / sqrt({n_vec})"), ("n", n_vec)])
            args.append(("null", f"{spec['null_val']:g}"))
            if spec["prior_kind"] == "moment":
                args.extend([("psd", f"{spec['psd']:.10g}"), ("type", '"moment"')])
            elif spec["prior_kind"] == "directional":
                args.extend([("pm", f"{spec['pm']:g}"), ("psd", f"{spec['psd']:g}"), ("type", '"directional"')])
            else:
                args.extend([("pm", f"{spec['pm']:g}"), ("psd", f"{0.0 if spec['prior_kind'] == 'point' else spec['psd']:g}")])
            args.extend([("dpm", f"{dpm:g}"), ("dpsd", f"{dpsd:g}")])
            if spec["prior_kind"] not in ("point", "directional"):
                args.append(("alternative", f'"{alt_r}"'))
            blocks.append(f"{label}\n{_call(fn, args)}")

    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# Registered NEO Analysis Entry Point
# ---------------------------------------------------------------------------


@jasp.analysis("BayesFactorSequentialDesign", options_model=BayesFactorSequentialDesignOptions)
def run_bayes_factor_sequential_design(
    data: jasp.Dataset | None,
    opts: BayesFactorSequentialDesignOptions,
) -> jasp.Report:
    report = jasp.Report()

    try:
        spec = resolve_bf_spec(opts)
        if spec["is_bin"]:
            raise ValueError("BayesFactorSequentialDesign supports t-tests and z-tests (not binomial proportion tests).")
        core = _compute_bfsd_core(
            opts.calculationTarget,
            opts.sampleSizeBasis,
            opts.lookScheduleType,
            opts.numberOfLooks,
            opts.firstInformationFraction,
            opts.initialSampleSize,
            opts.sampleSizeIncreasePerLook,
            opts.maximumSampleSize,
            opts.sampleSizeSchedule,
            opts.sampleSizeScheduleGroup2,
            opts.informationFractionSchedule,
            opts.lowerSearchBoundForMaximumSampleSize,
            opts.upperSearchBoundForMaximumSampleSize,
            opts.sampleSizeSearchStrategy,
            opts.exactIntegrationOverAllRegions,
            spec["is_t"],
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
            spec["dpm_h1"],
            spec["dpsd_h1"],
            spec["dpm_h0"],
            spec["dpsd_h0"],
            spec["t_range_mode"],
            spec["t_lo"],
            spec["t_hi"],
        )
    except Exception as exc:
        report.callout(
            "bfsd_error",
            f"Unable to compute sequential Bayes factor design: {exc}",
            level="error",
            title="Bayes Factor Sequential Design",
        )
        return report

    is_ss = opts.calculationTarget == "sampleSize"
    is_ind = spec["is_ind"]
    r1 = core["res_h1"]
    r0 = core["res_h0"]
    unreached = (not core["reached_h1"]) or (not core["reached_h0"])
    unreached_note = (
        f"The target probability could not be reached within the selected sample-size range "
        f"[{opts.lowerSearchBoundForMaximumSampleSize}, {opts.upperSearchBoundForMaximumSampleSize}]."
        if unreached
        else None
    )

    # 1. Design Summary Table (`sequential_evidence_results`)
    if opts.designSummary:
        cols = [
            jasp.TableColumn(key="designPrior", label="Design Prior", type="string"),
            jasp.TableColumn(key="evidenceThreshold", label="Evidence Threshold", type="string", overtitle="User Defined"),
        ]
        if is_ss:
            cols.append(jasp.TableColumn(key="targetProbability", label="Target Probability", type="number", overtitle="User Defined"))
        cols.append(jasp.TableColumn(key="actualProbability", label="Achieved Probability", type="number", overtitle="Computed"))
        if is_ind:
            cols.extend([
                jasp.TableColumn(key="maximumN", label="Maximum N₁", type="int", overtitle="Computed" if is_ss else "User Defined"),
                jasp.TableColumn(key="maximumN2", label="Maximum N₂", type="int", overtitle="Computed" if is_ss else "User Defined"),
            ])
        else:
            cols.append(jasp.TableColumn(key="maximumN", label="Maximum N", type="int", overtitle="Computed" if is_ss else "User Defined"))

        res_rows: list[dict[str, Any]] = []
        if not is_ss or opts.sampleSizeBasis in ("eachHypothesis", "bothHypotheses", "alternativeHypothesis"):
            row1: dict[str, Any] = {
                "designPrior": "Under H₁",
                "evidenceThreshold": evidence_threshold_label(spec["thresh_h1"], "h1"),
                "actualProbability": r1["cumpH1"][-1] if r1 else None,
                "maximumN": core["max_n_h1"],
            }
            if is_ss:
                row1["targetProbability"] = spec["target_h1"]
            if is_ind:
                row1["maximumN2"] = core["n2_seq_h1"][-1] if core["n2_seq_h1"] else None
            res_rows.append(row1)

        if not is_ss or opts.sampleSizeBasis in ("eachHypothesis", "bothHypotheses", "nullHypothesis"):
            row0: dict[str, Any] = {
                "designPrior": "Under H₀",
                "evidenceThreshold": evidence_threshold_label(spec["thresh_h0"], "h0"),
                "actualProbability": r0["cumpH0"][-1] if r0 else None,
                "maximumN": core["max_n_h0"],
            }
            if is_ss:
                row0["targetProbability"] = spec["target_h0"]
            if is_ind:
                row0["maximumN2"] = core["n2_seq_h0"][-1] if core["n2_seq_h0"] else None
            res_rows.append(row0)

        res_notes = [unreached_note] if unreached_note else []
        if is_ss and opts.sampleSizeSearchStrategy == "adaptive" and opts.lookScheduleType != "increase":
            res_notes.append(
                "Fast adaptive maximum sample-size search is enabled. Use Exhaustive search in Advanced for guaranteed global minimum."
            )
        report.table(
            "sequential_evidence_results",
            title="Bayes Factor Sequential Design",
            columns=cols,
            rows=res_rows,
            footnotes=make_footnotes(res_notes),
        )

    # 2. Sample Size Operating Characteristics (`sequential_evidence_sample_size_summary`)
    if opts.sampleSizeSummary:
        ss_rows: list[dict[str, Any]] = []
        for lbl, n_seq, res_obj in (("Under H₁", core["n1_seq_h1"], r1), ("Under H₀", core["n1_seq_h0"], r0)):
            ss_rows.append(
                {
                    "designPrior": lbl,
                    "looks": len(n_seq) if n_seq else None,
                    "firstN": n_seq[0] if n_seq else None,
                    "maximumN": n_seq[-1] if n_seq else None,
                    "meanN": res_obj["meanN"] if res_obj else None,
                    "sdN": res_obj["sdN"] if res_obj else None,
                }
            )
        report.table(
            "sequential_evidence_sample_size_summary",
            title="Sample Size Operating Characteristics",
            columns=[
                jasp.TableColumn(key="designPrior", label="Design Prior", type="string"),
                jasp.TableColumn(key="looks", label="Looks", type="int"),
                jasp.TableColumn(key="firstN", label="N₁" if is_ind else "N", type="int", overtitle="First Look"),
                jasp.TableColumn(key="maximumN", label="N₁" if is_ind else "N", type="int", overtitle="Maximum Sample Size"),
                jasp.TableColumn(key="meanN", label="N₁" if is_ind else "N", type="number", overtitle="Mean Sample Size"),
                jasp.TableColumn(key="sdN", label="N₁" if is_ind else "N", type="number", overtitle="Standard Deviation"),
            ],
            rows=ss_rows,
            footnotes=make_footnotes([unreached_note] if unreached_note else []),
        )

    # 3. Evidence Probabilities Table (`sequential_evidence_design_outcome`)
    if opts.evidenceProbabilities:
        out_rows = [
            {
                "under": "Under H₁",
                "null": r1["cumpH0"][-1] if r1 else None,
                "undecided": r1["cumpIndec"][-1] if r1 else None,
                "alternative": r1["cumpH1"][-1] if r1 else None,
            },
            {
                "under": "Under H₀",
                "null": r0["cumpH0"][-1] if r0 else None,
                "undecided": r0["cumpIndec"][-1] if r0 else None,
                "alternative": r0["cumpH1"][-1] if r0 else None,
            },
        ]
        report.table(
            "sequential_evidence_design_outcome",
            title="Bayes Factor Evidence Probabilities",
            columns=[
                jasp.TableColumn(key="under", label="Design Prior", type="string"),
                jasp.TableColumn(key="null", label="Evidence for H₀", type="number"),
                jasp.TableColumn(key="undecided", label="Inconclusive", type="number"),
                jasp.TableColumn(key="alternative", label="Evidence for H₁", type="number"),
            ],
            rows=out_rows,
            footnotes=make_footnotes([unreached_note] if unreached_note else []),
        )

    # 4. Design Specification Table (`sequential_evidence_priors`)
    if opts.designSpecification:
        emit_priors_table("sequential_evidence_priors", opts, spec, report)

    # 5. Cumulative Evidence Probabilities by Look (`sequential_evidence_stagewise_total`)
    if opts.cumulativeEvidenceProbabilities:
        cum_rows: list[dict[str, Any]] = []
        for lbl, n1s, n2s, res_obj in (
            ("Under H₁", core["n1_seq_h1"], core["n2_seq_h1"], r1),
            ("Under H₀", core["n1_seq_h0"], core["n2_seq_h0"], r0),
        ):
            if n1s is None or res_obj is None:
                continue
            for idx, nv in enumerate(n1s):
                row_c: dict[str, Any] = {
                    "designPrior": lbl,
                    "look": idx + 1,
                    "n": nv,
                    "null": res_obj["cumpH0"][idx],
                    "undecided": res_obj["cumpIndec"][idx],
                    "alternative": res_obj["cumpH1"][idx],
                }
                if is_ind and n2s:
                    row_c["n2"] = n2s[idx]
                cum_rows.append(row_c)
        cum_cols = [
            jasp.TableColumn(key="designPrior", label="Design Prior", type="string", combineAbove=True),
            jasp.TableColumn(key="look", label="Look", type="int"),
            jasp.TableColumn(key="n", label="N₁" if is_ind else "N", type="int"),
        ]
        if is_ind:
            cum_cols.append(jasp.TableColumn(key="n2", label="N₂", type="int"))
        cum_cols.extend([
            jasp.TableColumn(key="null", label="Evidence for H₀", type="number"),
            jasp.TableColumn(key="undecided", label="Inconclusive", type="number"),
            jasp.TableColumn(key="alternative", label="Evidence for H₁", type="number"),
        ])
        report.table(
            "sequential_evidence_stagewise_total",
            title="Cumulative Evidence Probabilities by Look",
            columns=cum_cols,
            rows=cum_rows,
        )

    # 6. Incremental Stopping Probabilities by Look (`sequential_evidence_stagewise_incremental`)
    if opts.incrementalStoppingProbabilities:
        inc_rows: list[dict[str, Any]] = []
        for lbl, n1s, n2s, res_obj in (
            ("Under H₁", core["n1_seq_h1"], core["n2_seq_h1"], r1),
            ("Under H₀", core["n1_seq_h0"], core["n2_seq_h0"], r0),
        ):
            if n1s is None or res_obj is None:
                continue
            for idx, nv in enumerate(n1s):
                row_i: dict[str, Any] = {
                    "designPrior": lbl,
                    "look": idx + 1,
                    "n": nv,
                    "null": res_obj["pH0"][idx],
                    "alternative": res_obj["pH1"][idx],
                    "totalStop": res_obj["pH0"][idx] + res_obj["pH1"][idx],
                }
                if is_ind and n2s:
                    row_i["n2"] = n2s[idx]
                inc_rows.append(row_i)
        inc_cols = [
            jasp.TableColumn(key="designPrior", label="Design Prior", type="string", combineAbove=True),
            jasp.TableColumn(key="look", label="Look", type="int"),
            jasp.TableColumn(key="n", label="N₁" if is_ind else "N", type="int"),
        ]
        if is_ind:
            inc_cols.append(jasp.TableColumn(key="n2", label="N₂", type="int"))
        inc_cols.extend([
            jasp.TableColumn(key="null", label="Stop for H₀", type="number"),
            jasp.TableColumn(key="alternative", label="Stop for H₁", type="number"),
            jasp.TableColumn(key="totalStop", label="Total Stopping", type="number"),
        ])
        report.table(
            "sequential_evidence_stagewise_incremental",
            title="Incremental Stopping Probabilities by Look",
            columns=inc_cols,
            rows=inc_rows,
        )

    # 7. Stopping Boundaries by Look (`sequential_evidence_boundaries`)
    if opts.stoppingBoundariesTable:
        ref_n1 = core["n1_seq_h1"] or core["n1_seq_h0"]
        ref_n2 = core["n2_seq_h1"] or core["n2_seq_h0"]
        ref_res = r1 or r0
        if ref_n1 is not None and ref_res is not None:
            stat_lbl = "t" if spec["is_t"] else "z"
            bnd_cols = [
                jasp.TableColumn(key="look", label="Look", type="int"),
                jasp.TableColumn(key="n", label="N₁" if is_ind else "N", type="int"),
            ]
            if is_ind:
                bnd_cols.append(jasp.TableColumn(key="n2", label="N₂", type="int"))
            bnd_cols.extend([
                jasp.TableColumn(key="h1Lower", label=f"Lower {stat_lbl}", type="number", overtitle="Evidence for H₁"),
                jasp.TableColumn(key="h1Upper", label=f"Upper {stat_lbl}", type="number", overtitle="Evidence for H₁"),
                jasp.TableColumn(key="h0Lower", label=f"Lower {stat_lbl}", type="number", overtitle="Evidence for H₀"),
                jasp.TableColumn(key="h0Upper", label=f"Upper {stat_lbl}", type="number", overtitle="Evidence for H₀"),
            ])
            bnd_rows: list[dict[str, Any]] = []
            for idx, (nv, bnd) in enumerate(zip(ref_n1, ref_res["boundaries"])):
                row_b: dict[str, Any] = {
                    "look": idx + 1,
                    "n": nv,
                    "h1Lower": bnd["h1Lower"],
                    "h1Upper": bnd["h1Upper"],
                    "h0Lower": bnd["h0Lower"],
                    "h0Upper": bnd["h0Upper"],
                }
                if is_ind and ref_n2:
                    row_b["n2"] = ref_n2[idx]
                bnd_rows.append(row_b)
            report.table(
                "sequential_evidence_boundaries",
                title="Stopping Boundaries by Look",
                columns=bnd_cols,
                rows=bnd_rows,
            )

    # 8. Explanatory text & Report
    if opts.explanatoryText:
        report.text(
            "sequential_evidence_explanation",
            (
                "Sequential Bayes factor design analysis evaluates cumulative stopping probabilities and expected "
                f"sample sizes across planned interim looks with stopping thresholds "
                f"{evidence_threshold_label(spec['thresh_h1'], 'h1')} and {evidence_threshold_label(spec['thresh_h0'], 'h0')}."
            ),
            title="Explanation",
        )

    if opts.generateReport:
        report.text(
            "sequential_evidence_report",
            _build_bfsd_report_text(opts, spec, core),
            title="Report",
        )

    # 9. Prior distribution plots
    emit_prior_plots("sequential_evidence", opts, spec, report)

    # 10. Cumulative Evidence Probabilities Plot
    if opts.cumulativeEvidenceProbabilitiesPlot:
        if opts.combineH1H0Figures and core["n1_seq_h1"] and r1 and core["n1_seq_h0"] and r0:
            chart_comb = _build_combined_cumulative_seq_plot(
                core["n1_seq_h1"], r1, core["n1_seq_h0"], r0, opts, is_ind
            )
            report.plot(
                "sequential_cumulative_combined_plot",
                "Cumulative Evidence Probabilities by Look",
                chart_comb,
                width=opts.plotWidth,
                height=opts.plotHeight,
            )
        else:
            if core["n1_seq_h1"] and r1:
                c1 = _build_cumulative_seq_plot(core["n1_seq_h1"], r1, opts, is_ind)
                report.plot(
                    "sequential_cumulative_h1_plot",
                    "Cumulative Evidence Probabilities by Look (Design Prior under H₁)",
                    c1,
                    width=opts.plotWidth,
                    height=opts.plotHeight,
                )
            if core["n1_seq_h0"] and r0:
                c0 = _build_cumulative_seq_plot(core["n1_seq_h0"], r0, opts, is_ind)
                report.plot(
                    "sequential_cumulative_h0_plot",
                    "Cumulative Evidence Probabilities by Look (Design Prior under H₀)",
                    c0,
                    width=opts.plotWidth,
                    height=opts.plotHeight,
                )

    # 11. Stopping Boundaries Plot
    if opts.stoppingBoundariesPlot:
        ref_n1 = core["n1_seq_h1"] or core["n1_seq_h0"]
        ref_res = r1 or r0
        if ref_n1 and ref_res:
            chart_b = _build_stopping_boundaries_seq_plot(ref_n1, ref_res["boundaries"], spec, opts)
            if chart_b is not None:
                report.plot(
                    "sequential_stopping_boundaries_plot",
                    "Stopping Boundaries",
                    chart_b,
                    width=opts.plotWidth,
                    height=opts.plotHeight,
                )

    # 12. Observed Data Analysis
    emit_observed_analysis("sequential_evidence", data, opts, spec, report)

    # 13. Reproducible R Code
    if opts.generateRCode:
        report.code(
            "sequential_evidence_r_code",
            _build_bfsd_r_code(opts, spec, core),
            language="r",
            title="R Code",
        )

    return report
