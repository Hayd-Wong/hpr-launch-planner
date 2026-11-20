"""Model vs. OpenRocket: rerun our model with each sim's own wind and compare landing points.

Spec target: within ~50 ft of OpenRocket's landing point, for every .ork with a saved sim.
The public suite uses the 17 example rockets bundled with OpenRocket 24.12 (60 sims); the
author's own Drago 3 XL design is checked too when its file is present (it isn't published).
Run scripts/validate_openrocket.py to print the full table.
"""

from functools import lru_cache

import pytest

from launchplanner.model.validation import TARGET_MISS_M, compare_with_openrocket
from launchplanner.ork import parse_ork_file
from launchplanner.units import m_to_ft
from tests.conftest import DRAGO_PATH, DUAL_PATH, EXAMPLE_PATHS, HAVE_DRAGO, needs_drago


@lru_cache(maxsize=None)
def design_for(path):
    return parse_ork_file(path)


PATHS = [*([DRAGO_PATH] if HAVE_DRAGO else []), *EXAMPLE_PATHS]
CASES = [(path, sim.name) for path in PATHS for sim in design_for(path).simulations]


@pytest.mark.parametrize("path, sim_name", CASES, ids=[f"{p.stem}::{s}" for p, s in CASES])
def test_landing_within_50_ft_of_openrocket(path, sim_name):
    design = design_for(path)
    row = compare_with_openrocket(design, design.simulation(sim_name))
    assert row is not None
    assert row.full_miss_m <= TARGET_MISS_M, (
        f"missed OpenRocket's landing point by {m_to_ft(row.full_miss_m):.1f} ft")


def test_examples_cover_sixty_sims():
    assert sum(len(design_for(p).simulations) for p in EXAMPLE_PATHS) == 60


def test_full_model_beats_layer_model_for_dual_deploy():
    """Why the full model is the default: on dual-deploy flights the layer model ignores the
    upwind carry after apogee and lands farther from OpenRocket's point."""
    design = design_for(DUAL_PATH)
    rows = [compare_with_openrocket(design, s) for s in design.simulations]
    assert sum(r.full_miss_m < r.layer_miss_m for r in rows) >= 5


@needs_drago
def test_drago_sims_within_6_ft():
    design = design_for(DRAGO_PATH)
    for sim in design.simulations:
        row = compare_with_openrocket(design, sim)
        assert m_to_ft(row.full_miss_m) < 6.0, sim.name


@needs_drago
def test_layer_model_alone_misses_the_drago():
    """On the author's Drago, ignoring the upwind carry puts the layer model more than 50 ft off
    on six of the seven sims."""
    design = design_for(DRAGO_PATH)
    rows = [compare_with_openrocket(design, s) for s in design.simulations]
    outside = [r.simulation for r in rows if r.layer_miss_m > TARGET_MISS_M]
    assert len(outside) == 6
    assert all(r.full_miss_m < r.layer_miss_m for r in rows)
