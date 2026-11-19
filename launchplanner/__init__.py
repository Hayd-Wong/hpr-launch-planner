"""Core package for the HPR launch-day planner.

Nothing in this package imports Streamlit, so every piece (parser, weather, model,
checks, report) can be tested and reused on its own. The UI lives in app.py/pages/.
"""

__version__ = "0.1.0"

# Shown on every page of the app and on every report.
DISCLAIMER = (
    "Planning aid only. This tool is NOT a replacement for the Range Safety Officer (RSO), "
    "the NAR/TRA safety codes, the site's waiver, or your own judgment at the pad. "
    "Predictions are estimates and can be wrong."
)
