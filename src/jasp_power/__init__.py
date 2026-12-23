"""NEO JASP Python NG Power module (`jaspPowerNeo`)."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import jasp

from .bayes_factor_design import BayesFactorDesignOptions, run_bayes_factor_design
from .bayes_factor_sequential import (
    BayesFactorSequentialDesignOptions,
    run_bayes_factor_sequential_design,
)
from .group_sequential import GroupSequentialDesignOptions, run_group_sequential_design
from .power import PowerOptions, run_power

_UI_DIR = Path(str(files("jasp_power") / "jaspPowerNeo"))

MODULE = jasp.JaspModule(
    name="jaspPowerNeo",
    version="0.1.0",
    analyses={
        "Power": run_power,
        "GroupSequentialDesign": run_group_sequential_design,
        "BayesFactorDesign": run_bayes_factor_design,
        "BayesFactorSequentialDesign": run_bayes_factor_sequential_design,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "MODULE",
    "PowerOptions",
    "GroupSequentialDesignOptions",
    "BayesFactorDesignOptions",
    "BayesFactorSequentialDesignOptions",
    "run_power",
    "run_group_sequential_design",
    "run_bayes_factor_design",
    "run_bayes_factor_sequential_design",
]
