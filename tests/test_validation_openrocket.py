"""Model vs. OpenRocket: rerun our model with each sim's own wind and compare landing points.

Spec target: within ~50 ft of OpenRocket's landing point, for every .ork with a saved sim.
Run scripts/validate_openrocket.py to print the full table.
"""

from functools import lru_cache

import pytest

from launchplanner.model.validation import TARGET_MISS_M, compare_with_openrocket
from launchplanner.ork import parse_ork_file
from launchplanner.units import m_to_ft
from tests.conftest import DRAGO_PATH, EXAMPLE_PATHS


@lru_cache(maxsize=None)
def design_for(path):
    return parse_ork_file(path)


CASES = [(path, sim.name) for path in [DRAGO_PATH, *EXAMPLE_PATHS] for sim in design_for(path).simulations]


@pytest.mark.parametrize("path, sim_name", CASES, ids=[f"{p.stem}::{s}" for p, s in CASES])
def test_landing_within_50_ft_of_openrocket(path, sim_name):
    design = design_for(path)
    row = compare_with_openrocket(design, design.simulation(sim_name))
    assert row is not None
    assert row.full_miss_m <= TARGET_MISS_M, (
        f"missed OpenRocket's landing point by {m_to_ft(row.full_miss_m):.1f} ft")


def test_drago_sims_within_6_ft():
    design = design_for(DRAGO_PATH)
    for sim in design.simulations:
        row = compare_with_openrocket(design, sim)
        assert m_to_ft(row.full_miss_m) < 6.0, sim.name


def test_layer_model_alone_misses_the_drago():
    """Why the full model is the default: ignoring the upwind carry after apogee puts the layer
    model more than 50 ft off on six of the seven Drago sims."""
    design = design_for(DRAGO_PATH)
    rows = [compare_with_openrocket(design, s) for s in design.simulations]
    outside = [r.simulation for r in rows if r.layer_miss_m > TARGET_MISS_M]
    assert len(outside) == 6
    assert all(r.full_miss_m < r.layer_miss_m for r in rows)
