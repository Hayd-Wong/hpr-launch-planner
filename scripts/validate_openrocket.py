"""Print how well the model reproduces OpenRocket's landing points.

Usage:
    .venv/bin/python scripts/validate_openrocket.py                   # bundled fixtures
    .venv/bin/python scripts/validate_openrocket.py path/to/rocket.ork  # your own files
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from launchplanner.model.validation import TARGET_MISS_M, compare_with_openrocket  # noqa: E402
from launchplanner.ork import parse_ork_file  # noqa: E402
from launchplanner.units import m_to_ft  # noqa: E402


def main(paths: list[Path]) -> int:
    rows = []
    for path in paths:
        design = parse_ork_file(path)
        for sim in design.simulations:
            row = compare_with_openrocket(design, sim)
            if row is not None:
                rows.append(row)
    print(f"{'rocket':32s} {'simulation':28s} {'apogee ft':>9s} {'OR landing (E,N) ft':>21s} "
          f"{'full miss ft':>12s} {'layer miss ft':>13s}")
    for r in rows:
        print(f"{r.rocket[:32]:32s} {r.simulation[:28]:28s} {m_to_ft(r.apogee_m):9.0f} "
              f"({m_to_ft(r.openrocket_east_m):8.1f},{m_to_ft(r.openrocket_north_m):7.1f}) "
              f"{m_to_ft(r.full_miss_m):12.1f} {m_to_ft(r.layer_miss_m):13.1f}")
    if not rows:
        print("No simulations with descent data found.")
        return 1
    full = [m_to_ft(r.full_miss_m) for r in rows]
    layer = [m_to_ft(r.layer_miss_m) for r in rows]
    target = m_to_ft(TARGET_MISS_M)
    print(f"\n{len(rows)} sims. Full model: worst {max(full):.1f} ft, "
          f"{sum(x <= target for x in full)}/{len(rows)} within {target:.0f} ft. "
          f"Layer model: worst {max(layer):.1f} ft, {sum(x <= target for x in layer)}/{len(rows)} within "
          f"{target:.0f} ft.")
    return 0 if max(full) <= target else 2


if __name__ == "__main__":
    args = [Path(a) for a in sys.argv[1:]]
    if not args:
        fixtures = ROOT / "tests" / "fixtures" / "ork"
        own = [p for p in [fixtures / "drago_3_xl.ork", *sorted((fixtures / "private").glob("*.ork"))] if p.exists()]
        args = [*own, *sorted((fixtures / "openrocket_24.12").glob("*.ork"))]
    raise SystemExit(main(args))
