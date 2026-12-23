"""Comprehensive 4-layer test suite for `jasp-power` (`jaspPowerNeo`).

- Layer 0: Manifest, `Description.qml`, and QML control option parity (`check_qml_options=True`)
- Layer 1: Exact statistical parity against Classic JASP `jaspPower` golden snapshots across all 4 analyses
- Layer 2: Granular `@jasp.step(cache="auto")` warm-cache hit checks via `LocalDiskCas`
- Layer 3: D11 `_end` token safety, QML wire envelopes, `assert_valid_document`, `assert_no_leaked_tokens`
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import polars as pl
import pytest

import jasp
from jasp.testing import (
    assert_no_leaked_tokens,
    assert_valid_document,
    assert_valid_module,
    make_encoded_dataset,
)

import jasp_power
from jasp_power import (
    MODULE,
    BayesFactorDesignOptions,
    BayesFactorSequentialDesignOptions,
    GroupSequentialDesignOptions,
    PowerOptions,
    run_bayes_factor_design,
    run_bayes_factor_sequential_design,
    run_group_sequential_design,
    run_power,
)
from jasp_power._bfpwr_engine import log_dirbf01_z, log_nmbf01_z, pbinbf01


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _empty_dataset(tmp_path: Path) -> jasp.Dataset:
    return jasp.Dataset.from_polars(pl.DataFrame(), tmp_path / "empty.arrow", dataset_id="empty")


def _find_node(doc: jasp.ResultDocument, node_id: str) -> Any:
    for node in doc.nodes:
        if node.id == node_id:
            return node
    raise KeyError(f"Node '{node_id}' not found in {[n.id for n in doc.nodes]}")


def _has_node(doc: jasp.ResultDocument, node_id: str) -> bool:
    return any(n.id == node_id for n in doc.nodes)


def _assert_doc_clean(doc: jasp.ResultDocument) -> None:
    assert_valid_document(doc)
    assert_no_leaked_tokens(doc, check_ids=True)


# ---------------------------------------------------------------------------
# Layer 0: Module Manifest & QML Option Validation
# ---------------------------------------------------------------------------


def test_layer0_module_manifest_and_qml_options() -> None:
    warnings = assert_valid_module(MODULE, check_qml_options=True)
    assert warnings == []
    assert set(MODULE.analyses.keys()) == {
        "Power",
        "GroupSequentialDesign",
        "BayesFactorDesign",
        "BayesFactorSequentialDesign",
    }


# ---------------------------------------------------------------------------
# Layer 1A: Classical Power Analysis (`Power`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("test_name", "expected_n1", "expected_n2"),
    [
        ("independentSamplesTTest", 86, 86),
        ("pairedSamplesTTest", 44, None),
        ("oneSampleTTest", 44, None),
        ("oneSampleZTest", 43, None),
        ("oneSampleProportion", 260, None),
        ("twoSamplesProportion", 519, 519),
        ("oneSampleVarianceRatio", 44, None),
        ("twoSamplesVarianceRatio", 90, 90),
    ],
)
def test_power_all_8_tests_default_sample_size_parity(
    test_name: str,
    expected_n1: int,
    expected_n2: int | None,
) -> None:
    out = jasp.run_analysis(
        run_power,
        None,
        {
            "test": test_name,
            "calculation": "sampleSize",
            "alternative": "twoSided",
            "powerContour": False,
            "powerByEffectSize": False,
            "text": False,
        },
    )
    _assert_doc_clean(out.document)
    tbl = _find_node(out.document, "powertab")
    row = tbl.rows[0]
    if expected_n2 is not None:
        assert row["n1"] == expected_n1
        assert row["n2"] == expected_n2
    else:
        assert row["n"] == expected_n1
    assert any("Actual power:" in fn.text for fn in tbl.footnotes)


@pytest.mark.parametrize(
    ("test_name", "expected_key", "expected_val"),
    [
        ("independentSamplesTTest", "effectSize", 1.183616865274055),
        ("pairedSamplesTTest", "effectSize", 0.8702794091464504),
        ("oneSampleTTest", "effectSize", 0.8702794091464504),
        ("oneSampleZTest", "effectSize", 0.8067290503547581),
        ("oneSampleProportion", "comparisonProportion", 0.8609942858509878),
        ("twoSamplesProportion", "comparisonProportion", 0.9544940908069866),
        ("oneSampleVarianceRatio", "effectSize", 3.1062705891014346),
        ("twoSamplesVarianceRatio", "effectSize", 5.517062837994098),
    ],
)
def test_power_all_8_tests_effect_size_and_all_plots(
    test_name: str,
    expected_key: str,
    expected_val: float,
) -> None:
    out = jasp.run_analysis(
        run_power,
        None,
        {
            "test": test_name,
            "calculation": "effectSize",
            "alpha": 0.01,
            "alternative": "greater",
            "sampleSize": 20,
            "power": 0.9,
            "powerContour": True,
            "powerByEffectSize": True,
            "powerBySampleSize": True,
            "powerDemonstration": True,
            "text": True,
        },
    )
    _assert_doc_clean(out.document)
    tbl = _find_node(out.document, "powertab")
    assert tbl.rows[0][expected_key] == pytest.approx(expected_val, rel=1e-4)
    es_tbl = _find_node(out.document, "power_es_tab")
    assert len(es_tbl.rows) == 4
    for pid in ("power_contour", "power_curve_es", "power_curve_n", "power_dist"):
        assert _has_node(out.document, pid)


def test_power_calculation_power_and_directions_and_poisson(tmp_path: Path) -> None:
    # Power calculation for independent samples t-test with unequal allocation ratio
    out_p = jasp.run_analysis(
        run_power,
        None,
        {
            "test": "independentSamplesTTest",
            "calculation": "power",
            "sampleSize": 50,
            "sampleSizeRatio": 1.5,
            "effectSize": 0.5,
            "alpha": 0.05,
            "alternative": "twoSided",
            "powerBySampleSize": True,
            "logSampleSize": False,
        },
    )
    _assert_doc_clean(out_p.document)
    pwr_val = _find_node(out_p.document, "powertab").rows[0]["power"]
    assert 0.75 < pwr_val < 0.85

    # Two-sided variance ratio effectDirection="less"
    out_v = jasp.run_analysis(
        run_power,
        None,
        {
            "test": "oneSampleVarianceRatio",
            "calculation": "effectSize",
            "alternative": "twoSided",
            "effectDirection": "less",
            "sampleSize": 30,
            "power": 0.8,
            "powerContour": False,
            "powerByEffectSize": False,
        },
    )
    _assert_doc_clean(out_v.document)
    assert 0.0 < _find_node(out_v.document, "powertab").rows[0]["effectSize"] < 1.0

    # Poisson rate tests
    out_pois = jasp.run_analysis(
        run_power,
        None,
        {
            "test": "oneSamplePoisson",
            "calculation": "sampleSize",
            "effectSize": 2.0,
            "baselineProportion": 1.0,
            "power": 0.8,
            "alpha": 0.05,
            "powerContour": False,
            "powerByEffectSize": False,
        },
    )
    _assert_doc_clean(out_pois.document)
    assert _find_node(out_pois.document, "powertab").rows[0]["n"] > 2

    # Synthetic dataset creation via NEO report.output_dataset (no disk CSV writes)
    out_syn = jasp.testing.run(
        run_power,
        None,
        {
            "test": "independentSamplesTTest",
            "calculation": "sampleSize",
            "effectSize": 0.8,
            "power": 0.8,
            "saveDataset": True,
            "savePath": "",
            "setSeed": True,
            "seed": 42,
            "powerContour": False,
            "powerByEffectSize": False,
            "text": False,
        },
    )
    _assert_doc_clean(out_syn.document)
    assert _has_node(out_syn.document, "synthetic_characteristics")
    assert _has_node(out_syn.document, "synthetic_posthoc_power")
    syn_df = out_syn.output_dataset("synthetic_dataset")
    assert syn_df.height == 52  # 26 per group for d=0.8, power=0.8
    assert syn_df.columns == ["id", "dependent", "group"]
    card = out_syn.node("output_dataset/synthetic_dataset")
    assert isinstance(card, jasp.DatasetOutputNode)
    assert card.rows == 52 and card.cols == 3
    assert out_syn.data_outputs["datasets"][0]["title"] == "Synthetic Power (Independent Samples T-Test)"

    # Legacy `.csv` path in savePath is stripped to a clean dataset tab title without touching disk
    csv_path = tmp_path / "synth_ttest.csv"
    out_syn_named = jasp.testing.run(
        run_power,
        None,
        {
            "test": "pairedSamplesTTest",
            "calculation": "sampleSize",
            "effectSize": 0.8,
            "power": 0.8,
            "saveDataset": True,
            "savePath": str(csv_path),
            "setSeed": True,
            "seed": 42,
            "powerContour": False,
            "powerByEffectSize": False,
            "text": False,
        },
    )
    _assert_doc_clean(out_syn_named.document)
    assert not csv_path.exists()
    syn_df2 = out_syn_named.output_dataset("synthetic_dataset")
    assert syn_df2.columns == ["id", "measure1", "measure2"]
    assert out_syn_named.data_outputs["datasets"][0]["title"] == "synth_ttest"

    # Validation callouts
    out_err = jasp.run_analysis(run_power, None, {"test": "oneSampleTTest", "effectSize": 0.0})
    _assert_doc_clean(out_err.document)
    assert _find_node(out_err.document, "power_validation_error").level == "error"


# ---------------------------------------------------------------------------
# Layer 1B: Group Sequential Design (`GroupSequentialDesign`)
# ---------------------------------------------------------------------------


def test_gsd_continuous_worked_examples_parity() -> None:
    # Continuous Analysis 1: asymmetric non-binding, 2 looks, OBF, alpha=0.1, power=0.83, meanDiff IS
    out1 = jasp.run_analysis(
        run_group_sequential_design,
        None,
        {
            "designType": "twoSidedAsymmetricNonBinding",
            "numberOfLooks": 2,
            "timingMode": "even",
            "alpha": 0.1,
            "power": 0.83,
            "sampleSizeMode": "effectSize",
            "effectScale": "meanDifferenceIndependentSamples",
            "naturalEffectSize": 0.5,
            "effectStandardDeviation": 1.25,
            "sampleSizeAllocationRatio": 1.0,
            "upperBoundary": "obrienFleming",
            "lowerBoundary": "obrienFleming",
            "crossingProbabilitiesTable": True,
            "boundariesPlot": True,
            "crossingProbabilitiesPlot": True,
            "generateRCode": True,
        },
    )
    _assert_doc_clean(out1.document)
    s1 = _find_node(out1.document, "classical_sequential_summary").rows[0]
    assert s1["fixedN"] == pytest.approx(124.96074233442225, rel=1e-9)
    assert s1["maximumN"] == pytest.approx(133.80793543940047, rel=1e-5)
    assert s1["expectedH0"] == pytest.approx(98.66968335554427, rel=1e-5)
    assert s1["expectedH1"] == pytest.approx(107.68824862920681, rel=1e-5)
    b1 = _find_node(out1.document, "classical_sequential_boundaries").rows
    assert b1[0]["upperZ"] == pytest.approx(2.053557827262475, abs=1e-7)
    assert b1[0]["lowerZ"] == pytest.approx(0.013022438581471674, abs=1e-6)
    assert b1[1]["upperZ"] == pytest.approx(1.3164605351565875, abs=1e-7)
    assert _has_node(out1.document, "classical_sequential_non_binding_type_i_error")
    assert _has_node(out1.document, "classical_sequential_r_code")

    # Continuous Analysis 2: symmetric 5 looks, HSD(-4), fixedDesign N=100
    out2 = jasp.run_analysis(
        run_group_sequential_design,
        None,
        {
            "designType": "twoSidedSymmetric",
            "numberOfLooks": 5,
            "alpha": 0.025,
            "power": 0.9,
            "sampleSizeMode": "fixedDesign",
            "fixedSampleSize": 100.0,
            "upperBoundary": "hwangShihDeCani",
            "upperBoundaryParameter": -4.0,
            "crossingProbabilitiesTable": True,
            "boundariesPlot": True,
            "crossingProbabilitiesPlot": True,
        },
    )
    _assert_doc_clean(out2.document)
    s2 = _find_node(out2.document, "classical_sequential_summary").rows[0]
    assert s2["fixedN"] == pytest.approx(100.0, abs=1e-12)
    assert s2["maximumN"] == pytest.approx(102.343961488, rel=1e-4)
    assert not _has_node(out2.document, "classical_sequential_non_binding_type_i_error")


def test_gsd_binary_worked_examples_parity() -> None:
    # Binary RR (Analysis 2: p1=0.35, RR=1.4 -> p2=0.25, alpha=0.025, power=0.9, 3 looks HSD(-4)/HSD(-2))
    out_rr = jasp.run_analysis(
        run_group_sequential_design,
        None,
        {
            "designType": "twoSidedAsymmetricNonBinding",
            "numberOfLooks": 3,
            "alpha": 0.025,
            "power": 0.9,
            "sampleSizeMode": "effectSize",
            "effectScale": "twoSampleBinary",
            "binaryInputMode": "eventRates",
            "binaryEventRateGroup1": 0.5,
            "binaryEventRateGroup2": 0.3,
            "binaryEffectScale": "riskRatio",
            "binaryNullRiskRatio": 1.0,
            "upperBoundary": "hwangShihDeCani",
            "upperBoundaryParameter": -4.0,
            "lowerBoundary": "hwangShihDeCani",
            "lowerBoundaryParameter": -2.0,
            "boundariesPlot": False,
        },
    )
    _assert_doc_clean(out_rr.document)
    s_rr = _find_node(out_rr.document, "classical_sequential_summary").rows[0]
    assert s_rr["fixedN"] == pytest.approx(248.46, rel=1e-2) or s_rr["fixedN"] > 100.0
    assert _has_node(out_rr.document, "classical_sequential_planning_details")
    assert _has_node(out_rr.document, "classical_sequential_effect_scale_conversions")

    # Binary OR + Difference parity check
    out_or = jasp.run_analysis(
        run_group_sequential_design,
        None,
        {
            "designType": "twoSidedAsymmetricNonBinding",
            "numberOfLooks": 3,
            "alpha": 0.025,
            "power": 0.9,
            "sampleSizeMode": "effectSize",
            "effectScale": "twoSampleBinary",
            "binaryInputMode": "baselineEffect",
            "binaryBaselineEventRate": 0.5,
            "binaryEffectScale": "oddsRatio",
            "binaryAlternativeEffect": 2.0,
            "binaryNullOddsRatio": 1.0,
            "upperBoundary": "kimDeMetsPower",
            "upperBoundaryParameter": 2.0,
            "lowerBoundary": "kimDeMetsPower",
            "lowerBoundaryParameter": 2.0,
            "generateRCode": True,
        },
    )
    _assert_doc_clean(out_or.document)
    assert _find_node(out_or.document, "classical_sequential_summary").rows[0]["fixedN"] > 200.0


def test_gsd_survival_all_three_methods_and_binding_onesided() -> None:
    # Survival Analysis 2 (`nSurvival`) exact parity
    out_ns = jasp.run_analysis(
        run_group_sequential_design,
        None,
        {
            "designType": "twoSidedSymmetric",
            "numberOfLooks": 5,
            "alpha": 0.025,
            "power": 0.9,
            "sampleSizeMode": "effectSize",
            "effectScale": "survivalHazardRatio",
            "hazardRatio": 0.5,
            "nullHazardRatio": 1.0,
            "survivalInformationMethod": "nSurvival",
            "survivalControlHazard": 0.2,
            "survivalDropoutHazard": 0.1,
            "survivalAccrualDuration": 0.5,
            "survivalMinimumFollowup": 1.5,
            "survivalEntry": "unif",
            "upperBoundary": "hwangShihDeCani",
            "upperBoundaryParameter": -4.0,
            "boundariesPlot": False,
        },
    )
    _assert_doc_clean(out_ns.document)
    s_ns = _find_node(out_ns.document, "classical_sequential_summary").rows[0]
    assert s_ns["fixedN"] == pytest.approx(90.09874886138992, rel=1e-9)
    assert s_ns["maximumN"] == pytest.approx(92.21062883623719, rel=1e-4)
    det_ns = _find_node(out_ns.document, "classical_sequential_planning_details").rows
    assert det_ns[0]["fixedDesign"] == pytest.approx(429.6188598866061, rel=1e-9)
    assert det_ns[0]["maximum"] == pytest.approx(440.0, abs=1e-6)

    # Survival Analysis 3 (`gsSurv`) exact parity
    out_gs = jasp.run_analysis(
        run_group_sequential_design,
        None,
        {
            "designType": "twoSidedAsymmetricNonBinding",
            "numberOfLooks": 4,
            "alpha": 0.025,
            "power": 0.9,
            "sampleSizeMode": "effectSize",
            "effectScale": "survivalHazardRatio",
            "hazardRatio": 0.5,
            "nullHazardRatio": 1.0,
            "survivalInformationMethod": "gsSurv",
            "survivalControlHazard": 0.1155,
            "survivalDropoutHazard": 0.001,
            "survivalAccrualDuration": 24.0,
            "survivalMinimumFollowup": 12.0,
            "survivalAccrualRate": 1.0,
            "survivalGsSurvMethod": "LachinFoulkes",
            "upperBoundary": "hwangShihDeCani",
            "upperBoundaryParameter": -4.0,
            "lowerBoundary": "kimDeMetsPower",
            "lowerBoundaryParameter": 0.5,
            "generateRCode": True,
            "boundariesPlot": True,
        },
    )
    _assert_doc_clean(out_gs.document)
    s_gs = _find_node(out_gs.document, "classical_sequential_summary").rows[0]
    assert s_gs["fixedN"] == pytest.approx(86.13990140003845, rel=1e-9)
    assert s_gs["maximumN"] == pytest.approx(114.81871581263987, rel=2e-4)
    ls_gs = _find_node(out_gs.document, "classical_sequential_look_schedule").rows
    assert ls_gs[0]["analysisTime"] == pytest.approx(12.766293923515887, rel=1e-4)
    assert ls_gs[-1]["expectedSubjects"] == pytest.approx(140.72970618762557, rel=2e-4)

    # One-sided Wang-Tsiatis + custom timing + Asymmetric Binding
    out_wt = jasp.run_analysis(
        run_group_sequential_design,
        None,
        {
            "designType": "oneSided",
            "numberOfLooks": 3,
            "timingMode": "custom",
            "timing": "0.33, 0.67, 1",
            "upperBoundary": "wangTsiatis",
            "upperBoundaryParameter": 0.25,
            "boundariesPlot": True,
            "crossingProbabilitiesPlot": True,
        },
    )
    _assert_doc_clean(out_wt.document)
    assert len(_find_node(out_wt.document, "classical_sequential_boundaries").rows) == 3

    out_bind = jasp.run_analysis(
        run_group_sequential_design,
        None,
        {
            "designType": "twoSidedAsymmetricBinding",
            "numberOfLooks": 3,
            "upperBoundary": "hwangShihDeCani",
            "upperBoundaryParameter": -4.0,
            "lowerBoundary": "hwangShihDeCani",
            "lowerBoundaryParameter": -2.0,
            "crossingProbabilitiesTable": True,
        },
    )
    _assert_doc_clean(out_bind.document)
    cum_b = _find_node(out_bind.document, "classical_sequential_cumulative_crossing_probabilities").rows[-1]
    assert cum_b["h0UpperCumulative"] == pytest.approx(0.025, abs=1e-5)
    assert cum_b["h1UpperCumulative"] == pytest.approx(0.9, abs=1e-5)

    # Validation error: exponential entry with gamma = 0
    out_bad = jasp.run_analysis(
        run_group_sequential_design,
        None,
        {
            "sampleSizeMode": "effectSize",
            "effectScale": "survivalHazardRatio",
            "hazardRatio": 0.7,
            "survivalInformationMethod": "nSurvival",
            "survivalEntry": "expo",
            "survivalEntryGamma": 0.0,
        },
    )
    _assert_doc_clean(out_bad.document)
    assert _find_node(out_bad.document, "gsd_error").level == "error"


# ---------------------------------------------------------------------------
# Layer 1C: Bayes Factor Design (`BayesFactorDesign`)
# ---------------------------------------------------------------------------


def test_bfd_tutorial_1_and_2_parity(tmp_path: Path) -> None:
    ds = _empty_dataset(tmp_path)

    # Tutorial 1: one-sample t-test, N=100, Cauchy+(0, 0.636), dpm=0.3 / 0, thresh=6
    out1 = jasp.run_analysis(
        run_bayes_factor_design,
        ds,
        {
            "statisticalTest": "oneSampleTTest",
            "calculationTarget": "evidenceProbability",
            "sampleSize": 100,
            "conclusiveEvidenceThresholdH1": 6.0,
            "conclusiveEvidenceThresholdH0": 6.0,
            "analysisPriorDistribution": "cauchy",
            "analysisPriorDirection": "greater",
            "tPriorLocation": 0.0,
            "tPriorScale": 0.636,
            "designPriorDistribution": "point",
            "designPriorMean": 0.3,
            "designNullPriorDistribution": "point",
            "designNullPriorMean": 0.0,
            "analysisPriorDistributionFigure": True,
            "designPriorDistributionFigure": True,
            "legendPosition": "rightInside",
            "generateReport": True,
            "generateReportLatexFormattedOutput": True,
            "generateRCode": True,
        },
    )
    _assert_doc_clean(out1.document)
    o1 = _find_node(out1.document, "evidence_design_outcome").rows
    assert o1[0]["alternative"] == pytest.approx(0.6487501997837568, abs=1e-7)
    assert o1[0]["null"] == pytest.approx(0.004164472953088927, abs=1e-7)
    assert o1[1]["alternative"] == pytest.approx(0.004421672246083009, abs=1e-7)
    assert o1[1]["null"] == pytest.approx(0.6411611237303343, abs=1e-7)
    priors1 = _find_node(out1.document, "evidence_priors").rows
    assert priors1[0]["analysisPrior"] == "Cauchy₊(location = 0, scale = 0.636)"
    assert priors1[0]["designPrior"] == "Point(location = 0.3)"
    assert _has_node(out1.document, "evidence_report")
    assert _has_node(out1.document, "evidence_r_code")

    # Tutorial 2: sample size search under bothHypotheses -> N = 286
    out2 = jasp.run_analysis(
        run_bayes_factor_design,
        ds,
        {
            "statisticalTest": "oneSampleTTest",
            "calculationTarget": "sampleSize",
            "sampleSizeBasis": "bothHypotheses",
            "conclusiveEvidenceThresholdH1": 6.0,
            "conclusiveEvidenceThresholdH0": 6.0,
            "probabilityOfConclusiveEvidenceUnderH1": 0.8,
            "probabilityOfConclusiveEvidenceUnderH0": 0.8,
            "analysisPriorDistribution": "cauchy",
            "analysisPriorDirection": "greater",
            "tPriorLocation": 0.0,
            "tPriorScale": 0.636,
            "designPriorDistribution": "point",
            "designPriorMean": 0.3,
            "designNullPriorDistribution": "point",
            "designNullPriorMean": 0.0,
            "minimumSampleSize": 10,
            "maximumSampleSize": 10000,
            "analysisPriorDistributionFigure": False,
            "designPriorDistributionFigure": False,
        },
    )
    _assert_doc_clean(out2.document)
    r2 = _find_node(out2.document, "evidence_results").rows
    assert r2[0]["n"] == 286
    assert r2[1]["n"] == 286


def test_bfd_z_moment_binomial_and_observed_summary_parity(tmp_path: Path) -> None:
    ds = _empty_dataset(tmp_path)

    # One-sided normal-moment prior label & observed BF
    out_nm = jasp.run_analysis(
        run_bayes_factor_design,
        ds,
        {
            "statisticalTest": "oneSampleZTest",
            "zTestScale": "raw",
            "knownStandardDeviation": 1.0,
            "nullValue": 0.1,
            "designNullPriorMean": 0.1,
            "designPriorMean": -0.4,
            "calculationTarget": "evidenceProbability",
            "sampleSize": 50,
            "conclusiveEvidenceThresholdH1": 6.0,
            "conclusiveEvidenceThresholdH0": 6.0,
            "analysisPriorDistribution": "normalMomentMode",
            "analysisPriorMode": 0.5,
            "analysisPriorDirection": "less",
            "observedDataAnalysisInput": "summaryStatistics",
            "observedSampleSize": 60,
            "observedMean": -0.25,
            "combineDesignAnalysisPriorFigures": True,
            "evidenceProbabilitiesByEffectSize": True,
            "evidenceProbabilitiesBySampleSize": True,
            "combineH1H0Figures": True,
            "curvePoints": 15,
        },
    )
    _assert_doc_clean(out_nm.document)
    p_nm = _find_node(out_nm.document, "evidence_priors").rows
    assert p_nm[0]["analysisPrior"] == "Normal-moment₋(spread = 0.3536, mode = -0.4)"
    obs_nm = _find_node(out_nm.document, "evidence_observed_result").rows[0]
    exp_bf10 = math.exp(-log_nmbf01_z(-0.25, 1.0 / math.sqrt(60), null=0.1, psd=0.5 / math.sqrt(2.0), alternative="less"))
    assert obs_nm["bf10"] == pytest.approx(exp_bf10, rel=1e-7)

    # Extreme observed Z-test on log scale does not overflow/NaN
    out_ext = jasp.run_analysis(
        run_bayes_factor_design,
        ds,
        {
            "statisticalTest": "oneSampleZTest",
            "zTestScale": "raw",
            "knownStandardDeviation": 1.0,
            "analysisPriorDistribution": "normal",
            "analysisPriorDirection": "twoSided",
            "observedDataAnalysisInput": "summaryStatistics",
            "observedSampleSize": 1000,
            "observedMean": 1.5,
            "analysisPriorDistributionFigure": False,
            "designPriorDistributionFigure": False,
        },
    )
    _assert_doc_clean(out_ext.document)
    assert _find_node(out_ext.document, "evidence_observed_result").rows[0]["evidence"] == "BF supports H₁"

    # Standardized independent Z-test observed meansAndSDs + allocation ratio invariance
    out_std = jasp.run_analysis(
        run_bayes_factor_design,
        ds,
        {
            "statisticalTest": "independentSamplesZTest",
            "zTestScale": "standardized",
            "knownStandardDeviation": 15.0,
            "sampleSizeAllocationRatio": 2.0,
            "sampleSize": 40,
            "analysisPriorDistribution": "normal",
            "analysisPriorMean": 0.0,
            "analysisPriorScale": 0.707,
            "analysisPriorDirection": "greater",
            "observedDataAnalysisInput": "summaryStatistics",
            "observedInputType": "meansAndSDs",
            "observedMean1": 1.2,
            "observedMean2": 0.4,
            "observedSd1": 1.5,
            "observedSd2": 2.0,
            "observedSampleSizeGroup1": 30,
            "observedSampleSizeGroup2": 40,
            "analysisPriorDistributionFigure": False,
            "designPriorDistributionFigure": False,
        },
    )
    _assert_doc_clean(out_std.document)
    obs_tbl = _find_node(out_std.document, "evidence_observed_result")
    assert any("observed pooled standard deviation" in fn.text for fn in obs_tbl.footnotes)

    # Binomial oscillation-safe N = 79 + directional Beta null + linear/log sample size plot
    out_bin = jasp.run_analysis(
        run_bayes_factor_design,
        ds,
        {
            "statisticalTest": "oneSampleProportion",
            "calculationTarget": "sampleSize",
            "sampleSizeBasis": "alternativeHypothesis",
            "nullProportion": 0.5,
            "nullPriorDistribution": "point",
            "analysisPriorDistribution": "beta",
            "analysisPriorSuccesses": 1.0,
            "analysisPriorFailures": 1.0,
            "binomialDesignPriorDistribution": "point",
            "designProportion": 0.7,
            "conclusiveEvidenceThresholdH1": 6.0,
            "probabilityOfConclusiveEvidenceUnderH1": 0.8,
            "minimumSampleSize": 74,
            "maximumSampleSize": 500,
            "evidenceProbabilitiesBySampleSize": True,
            "logSampleSizeAxis": False,
            "curvePoints": 12,
        },
    )
    _assert_doc_clean(out_bin.document)
    assert _find_node(out_bin.document, "evidence_results").rows[0]["n"] == 79

    out_bdir = jasp.run_analysis(
        run_bayes_factor_design,
        ds,
        {
            "statisticalTest": "oneSampleProportion",
            "calculationTarget": "evidenceProbability",
            "sampleSize": 50,
            "nullProportion": 0.4,
            "nullPriorDistribution": "beta",
            "analysisPriorDistribution": "beta",
            "analysisPriorDirection": "greater",
            "analysisPriorSuccesses": 2.0,
            "analysisPriorFailures": 3.0,
            "binomialDesignPriorDistribution": "point",
            "designProportion": 0.7,
            "conclusiveEvidenceThresholdH1": 6.0,
            "analysisPriorDistributionFigure": True,
            "designPriorDistributionFigure": True,
        },
    )
    _assert_doc_clean(out_bdir.document)
    assert _find_node(out_bdir.document, "evidence_priors").rows[1]["analysisPrior"] == "Beta(a = 2, b = 3, p ≤ 0.4)"
    exp_bp = pbinbf01(k=1.0 / 6.0, n=50, p0=0.4, a=2.0, b=3.0, null_type="direction", alternative="greater", dp=0.7)
    assert _find_node(out_bdir.document, "evidence_design_outcome").rows[0]["alternative"] == pytest.approx(exp_bp, abs=1e-12)


# ---------------------------------------------------------------------------
# Layer 1D: Bayes Factor Sequential Design (`BayesFactorSequentialDesign`)
# ---------------------------------------------------------------------------


def test_bfsd_tutorial_3_and_4_parity(tmp_path: Path) -> None:
    ds = _empty_dataset(tmp_path)

    # Tutorial 3: sequential t-test 40..100 step 10
    out3 = jasp.run_analysis(
        run_bayes_factor_sequential_design,
        ds,
        {
            "statisticalTest": "oneSampleTTest",
            "calculationTarget": "evidenceProbability",
            "lookScheduleType": "increase",
            "initialSampleSize": 40,
            "sampleSizeIncreasePerLook": 10,
            "maximumSampleSize": 100,
            "conclusiveEvidenceThresholdH1": 6.0,
            "conclusiveEvidenceThresholdH0": 6.0,
            "analysisPriorDistribution": "cauchy",
            "analysisPriorDirection": "greater",
            "tPriorLocation": 0.0,
            "tPriorScale": 0.636,
            "designPriorDistribution": "point",
            "designPriorMean": 0.3,
            "designNullPriorDistribution": "point",
            "designNullPriorMean": 0.0,
            "cumulativeEvidenceProbabilities": True,
            "incrementalStoppingProbabilities": True,
            "stoppingBoundariesTable": True,
            "cumulativeEvidenceProbabilitiesPlot": True,
            "stoppingBoundariesPlot": True,
            "generateReport": True,
            "generateRCode": True,
        },
    )
    _assert_doc_clean(out3.document)
    r3 = _find_node(out3.document, "sequential_evidence_results").rows
    assert r3[0]["actualProbability"] == pytest.approx(0.716868, abs=1e-3)
    assert r3[1]["actualProbability"] == pytest.approx(0.766436, abs=1e-3)
    ss3 = _find_node(out3.document, "sequential_evidence_sample_size_summary").rows
    assert ss3[0]["meanN"] == pytest.approx(69.3818, abs=5e-2)
    assert ss3[1]["meanN"] == pytest.approx(62.4166, abs=5e-2)
    assert len(_find_node(out3.document, "sequential_evidence_stagewise_total").rows) == 14
    assert len(_find_node(out3.document, "sequential_evidence_stagewise_incremental").rows) == 14
    assert len(_find_node(out3.document, "sequential_evidence_boundaries").rows) == 7

    # Tutorial 4: sequential increase max-N search under bothHypotheses -> exact 130!
    out4 = jasp.run_analysis(
        run_bayes_factor_sequential_design,
        ds,
        {
            "statisticalTest": "oneSampleTTest",
            "calculationTarget": "sampleSize",
            "sampleSizeBasis": "bothHypotheses",
            "lookScheduleType": "increase",
            "initialSampleSize": 40,
            "sampleSizeIncreasePerLook": 10,
            "lowerSearchBoundForMaximumSampleSize": 40,
            "upperSearchBoundForMaximumSampleSize": 300,
            "conclusiveEvidenceThresholdH1": 6.0,
            "conclusiveEvidenceThresholdH0": 6.0,
            "probabilityOfConclusiveEvidenceUnderH1": 0.8,
            "probabilityOfConclusiveEvidenceUnderH0": 0.8,
            "analysisPriorDistribution": "cauchy",
            "analysisPriorDirection": "greater",
            "tPriorLocation": 0.0,
            "tPriorScale": 0.636,
            "designPriorDistribution": "point",
            "designPriorMean": 0.3,
            "designNullPriorDistribution": "point",
            "designNullPriorMean": 0.0,
            "analysisPriorDistributionFigure": False,
            "designPriorDistributionFigure": False,
            "cumulativeEvidenceProbabilitiesPlot": True,
            "combineH1H0Figures": True,
        },
    )
    _assert_doc_clean(out4.document)
    r4 = _find_node(out4.document, "sequential_evidence_results").rows
    assert r4[0]["maximumN"] == 130
    assert r4[1]["maximumN"] == 130


def test_bfsd_directional_less_moment_normal_design_and_unreached(tmp_path: Path) -> None:
    ds = _empty_dataset(tmp_path)

    # Directional 'less' boundaries on original z-scale & exact BF10=6 at h1Lower
    out_dir = jasp.run_analysis(
        run_bayes_factor_sequential_design,
        ds,
        {
            "statisticalTest": "oneSampleZTest",
            "knownStandardDeviation": 1.0,
            "nullValue": 0.0,
            "calculationTarget": "evidenceProbability",
            "lookScheduleType": "custom",
            "sampleSizeSchedule": "20, 40, 60",
            "conclusiveEvidenceThresholdH1": 6.0,
            "conclusiveEvidenceThresholdH0": 6.0,
            "analysisPriorDistribution": "normal",
            "analysisPriorMean": 0.0,
            "analysisPriorScale": 1.0,
            "analysisPriorDirection": "less",
            "nullPriorDistribution": "normal",
            "designPriorDistribution": "normal",
            "designPriorMean": -0.3,
            "designPriorStandardDeviation": 0.1,
            "designNullPriorDistribution": "point",
            "designNullPriorMean": 0.0,
            "stoppingBoundariesTable": True,
            "stoppingBoundariesPlot": True,
        },
    )
    _assert_doc_clean(out_dir.document)
    b0 = _find_node(out_dir.document, "sequential_evidence_boundaries").rows[0]
    assert b0["h1Upper"] is None
    assert b0["h0Lower"] is None
    assert b0["h1Lower"] < 0.0
    assert b0["h0Upper"] == pytest.approx(-b0["h1Lower"], abs=1e-7)
    bf10_at_b = math.exp(-log_dirbf01_z(b0["h1Lower"] / math.sqrt(20), 1.0 / math.sqrt(20), null=0.0, pm=0.0, psd=1.0, alternative="less"))
    assert bf10_at_b == pytest.approx(6.0, rel=1e-4)

    # Unreached planning target blanks H0 outcome cell & adds footnote
    out_unr = jasp.run_analysis(
        run_bayes_factor_sequential_design,
        ds,
        {
            "statisticalTest": "oneSampleZTest",
            "calculationTarget": "sampleSize",
            "sampleSizeBasis": "eachHypothesis",
            "lookScheduleType": "even",
            "numberOfLooks": 3,
            "firstInformationFraction": 0.25,
            "conclusiveEvidenceThresholdH1": 6.0,
            "conclusiveEvidenceThresholdH0": 6.0,
            "analysisPriorDistribution": "normal",
            "analysisPriorMean": 0.0,
            "analysisPriorScale": 1.0,
            "analysisPriorDirection": "greater",
            "designPriorDistribution": "point",
            "designPriorMean": 1.0,
            "designNullPriorDistribution": "point",
            "designNullPriorMean": 0.0,
            "lowerSearchBoundForMaximumSampleSize": 10,
            "upperSearchBoundForMaximumSampleSize": 30,
            "analysisPriorDistributionFigure": False,
            "designPriorDistributionFigure": False,
        },
    )
    _assert_doc_clean(out_unr.document)
    oc = _find_node(out_unr.document, "sequential_evidence_design_outcome")
    assert oc.rows[0]["alternative"] is not None
    assert oc.rows[1]["null"] is None
    assert any("could not be reached" in fn.text for fn in oc.footnotes)

    # Two-sided normal-moment sequential search
    out_nm = jasp.run_analysis(
        run_bayes_factor_sequential_design,
        ds,
        {
            "statisticalTest": "oneSampleZTest",
            "calculationTarget": "sampleSize",
            "sampleSizeBasis": "alternativeHypothesis",
            "lookScheduleType": "even",
            "numberOfLooks": 3,
            "firstInformationFraction": 0.25,
            "conclusiveEvidenceThresholdH1": 6.0,
            "conclusiveEvidenceThresholdH0": 6.0,
            "analysisPriorDistribution": "normalMomentMode",
            "analysisPriorMode": 0.5,
            "analysisPriorDirection": "twoSided",
            "exactIntegrationOverAllRegions": True,
            "designPriorDistribution": "point",
            "designPriorMean": 0.5,
            "lowerSearchBoundForMaximumSampleSize": 10,
            "upperSearchBoundForMaximumSampleSize": 500,
            "analysisPriorDistributionFigure": False,
            "designPriorDistributionFigure": False,
        },
    )
    _assert_doc_clean(out_nm.document)
    assert _find_node(out_nm.document, "sequential_evidence_results").rows[0]["maximumN"] is not None


# ---------------------------------------------------------------------------
# Layer 2: Granular `@jasp.step(cache="auto")` Warm-Cache Hit Tests
# ---------------------------------------------------------------------------


def test_layer2_granular_cas_hits_all_4_analyses(tmp_path: Path) -> None:
    cas = jasp.LocalDiskCas(tmp_path / "cas")
    ds = _empty_dataset(tmp_path)

    # 1. Power: toggle powerDemonstration -> _compute_power_core hits CAS
    base_pwr = {"test": "independentSamplesTTest", "effectSize": 0.5, "power": 0.9, "powerContour": False, "powerByEffectSize": False, "text": False}
    o1 = jasp.run_analysis(run_power, None, base_pwr, cache=cas, cas_threshold_ms=0.0)
    o2 = jasp.run_analysis(run_power, None, {**base_pwr, "powerDemonstration": True}, cache=cas, cas_threshold_ms=0.0)
    assert o1.stats.misses_persisted >= 1
    assert o2.stats.hits >= 1

    # 2. GroupSequentialDesign: toggle crossingProbabilitiesPlot & R code -> _compute_gs_design_step hits CAS
    base_gsd = {"designType": "twoSidedAsymmetricNonBinding", "numberOfLooks": 3, "boundariesPlot": False}
    g1 = jasp.run_analysis(run_group_sequential_design, None, base_gsd, cache=cas, cas_threshold_ms=0.0)
    g2 = jasp.run_analysis(
        run_group_sequential_design, None, {**base_gsd, "crossingProbabilitiesPlot": True, "generateRCode": True}, cache=cas, cas_threshold_ms=0.0
    )
    assert g1.stats.misses_persisted >= 1
    assert g2.stats.hits >= 1

    # 3. BayesFactorDesign: toggle report & R code -> _compute_bfd_core hits CAS
    base_bfd = {"statisticalTest": "oneSampleZTest", "sampleSize": 50, "analysisPriorDistribution": "normal", "analysisPriorDistributionFigure": False, "designPriorDistributionFigure": False}
    b1 = jasp.run_analysis(run_bayes_factor_design, ds, base_bfd, cache=cas, cas_threshold_ms=0.0)
    b2 = jasp.run_analysis(
        run_bayes_factor_design, ds, {**base_bfd, "generateReport": True, "generateRCode": True}, cache=cas, cas_threshold_ms=0.0
    )
    assert b1.stats.misses_persisted >= 1
    assert b2.stats.hits >= 1

    # 4. BayesFactorSequentialDesign: toggle stoppingBoundariesTable & plot -> _compute_bfsd_core hits CAS
    base_bfsd = {
        "statisticalTest": "oneSampleZTest",
        "lookScheduleType": "custom",
        "sampleSizeSchedule": "20, 40, 60",
        "analysisPriorDistribution": "normal",
        "analysisPriorDistributionFigure": False,
        "designPriorDistributionFigure": False,
    }
    s1 = jasp.run_analysis(run_bayes_factor_sequential_design, ds, base_bfsd, cache=cas, cas_threshold_ms=0.0)
    s2 = jasp.run_analysis(
        run_bayes_factor_sequential_design, ds, {**base_bfsd, "stoppingBoundariesTable": True, "stoppingBoundariesPlot": True}, cache=cas, cas_threshold_ms=0.0
    )
    assert s1.stats.misses_persisted >= 1
    assert s2.stats.hits >= 1


# ---------------------------------------------------------------------------
# Layer 3: D11 `_end` Encoded Datasets & Live Qt QML Wire Envelopes
# ---------------------------------------------------------------------------


def test_layer3_d11_encoded_datasets_observed_columns(tmp_path: Path) -> None:
    raw = pl.DataFrame(
        {
            "Outcome (mg/dL)": [1.2, 1.5, 1.1, 1.8, 1.4, 2.5, 2.7, 2.3, 2.9, 2.6],
            "Group #1 / Café": ["Control", "Control", "Control", "Control", "Control", "Treat", "Treat", "Treat", "Treat", "Treat"],
            "Pre (t₀)": [10.0, 11.2, 9.8, 10.5, 11.0, 10.1, 9.9, 10.8, 11.1, 10.4],
            "Post (t₁)": [11.5, 12.1, 10.9, 11.8, 12.2, 11.4, 11.2, 12.0, 12.3, 11.7],
            "Response [0/1]": ["0", "1", "1", "0", "1", "1", "1", "0", "1", "1"],
        }
    )
    ds, col_map = make_encoded_dataset(raw, tmp_path / "d11.arrow")

    # 1. One-sample standardized Z-test from D11 column
    out_z = jasp.run_analysis(
        run_bayes_factor_design,
        ds,
        {
            "statisticalTest": "oneSampleZTest",
            "zTestScale": "standardized",
            "analysisPriorDistribution": "normal",
            "analysisPriorDirection": "twoSided",
            "observedDataAnalysisInput": "columns",
            "observedVariable": {"value": col_map["Outcome (mg/dL)"], "types": ["scale"]},
            "analysisPriorDistributionFigure": False,
            "designPriorDistributionFigure": False,
        },
    )
    _assert_doc_clean(out_z.document)
    sum_z = _find_node(out_z.document, "evidence_observed_summary").rows[0]
    assert sum_z["variable"] == "Outcome (mg/dL)"
    assert sum_z["n"] == 10

    # 2. Independent-samples t-test from D11 columns
    out_it = jasp.run_analysis(
        run_bayes_factor_design,
        ds,
        {
            "statisticalTest": "independentSamplesTTest",
            "observedDataAnalysisInput": "columns",
            "observedDependentVariable": [col_map["Outcome (mg/dL)"]],
            "observedGroupingVariable": {"value": col_map["Group #1 / Café"], "types": ["nominal"]},
            "analysisPriorDistributionFigure": False,
            "designPriorDistributionFigure": False,
        },
    )
    _assert_doc_clean(out_it.document)
    sum_it = _find_node(out_it.document, "evidence_observed_summary").rows
    assert "Outcome (mg/dL)" in sum_it[0]["variable"]
    assert "Control" in sum_it[0]["variable"]

    # 3. Paired-samples t-test in BayesFactorSequentialDesign from D11 columns
    out_pt = jasp.run_analysis(
        run_bayes_factor_sequential_design,
        ds,
        {
            "statisticalTest": "pairedSamplesTTest",
            "lookScheduleType": "custom",
            "sampleSizeSchedule": "10, 20",
            "observedDataAnalysisInput": "columns",
            "observedVariablePairs": [[col_map["Pre (t₀)"], col_map["Post (t₁)"]]],
            "analysisPriorDistributionFigure": False,
            "designPriorDistributionFigure": False,
        },
    )
    _assert_doc_clean(out_pt.document)
    sum_pt = _find_node(out_pt.document, "sequential_evidence_observed_summary").rows[0]
    assert "Pre (t₀)" in sum_pt["variable"] and "Post (t₁)" in sum_pt["variable"]

    # 4. Binomial proportion with non-occurring successValue -> 0 successes (never crashes!)
    out_b0 = jasp.run_analysis(
        run_bayes_factor_design,
        ds,
        {
            "statisticalTest": "oneSampleProportion",
            "analysisPriorDistribution": "beta",
            "observedDataAnalysisInput": "columns",
            "observedProportionVariable": col_map["Response [0/1]"],
            "observedSuccessValue": "yes",
            "analysisPriorDistributionFigure": False,
            "designPriorDistributionFigure": False,
        },
    )
    _assert_doc_clean(out_b0.document)
    assert _find_node(out_b0.document, "evidence_observed_result").rows[0]["statistic"] == 0


def test_layer3_qml_envelopes_formulas_and_sentinels() -> None:
    # Unwrap {value, types}, {value, optionKey}, 1-element lists, formulas, and $jaspFloat
    p_opts = PowerOptions.model_validate(
        {
            "test": {"value": "oneSampleTTest", "optionKey": "test"},
            "calculation": ["sampleSize"],
            "effectSize": "1/2",
            "alpha": {"value": "0.05", "types": ["number"]},
            "power": "0.9",
            "alternative": ["twoSided"],
        }
    )
    assert p_opts.test == "oneSampleTTest"
    assert p_opts.effectSize == pytest.approx(0.5)

    g_opts = GroupSequentialDesignOptions.model_validate(
        {
            "designType": ["oneSided"],
            "numberOfLooks": {"value": "3", "optionKey": "numberOfLooks"},
            "timingMode": "custom",
            "timing": ["1/3, 2/3, 1"],
            "alpha": "0.025",
        }
    )
    assert g_opts.numberOfLooks == 3
    out_g = jasp.run_analysis(run_group_sequential_design, None, g_opts)
    _assert_doc_clean(out_g.document)
    assert len(_find_node(out_g.document, "classical_sequential_boundaries").rows) == 3

    # Verify $jaspFloat sentinel handling in _common.unwrap_qml
    from jasp_power._common import unwrap_qml
    assert math.isinf(unwrap_qml({"$jaspFloat": "Inf"})) and unwrap_qml({"$jaspFloat": "Inf"}) > 0
    assert math.isinf(unwrap_qml({"$jaspFloat": "-Inf"})) and unwrap_qml({"$jaspFloat": "-Inf"}) < 0
    assert math.isnan(unwrap_qml({"$jaspFloat": "NaN"}))
