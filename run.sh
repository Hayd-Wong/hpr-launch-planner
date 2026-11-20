#!/usr/bin/env bash
# Start the HPR Launch Planner (macOS / Linux):   ./run.sh   (or: bash run.sh)
# The first run creates a private Python environment in .venv and installs the
# requirements, which takes a few minutes. Later runs start in seconds.
set -euo pipefail
cd "$(dirname "$0")"

find_python() {
  for cmd in python3.13 python3.12 python3.11 python3 python; do
    if command -v "$cmd" >/dev/null 2>&1 &&
       "$cmd" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1; then
      echo "$cmd"
      return 0
    fi
  done
  return 1
}

if [ ! -x .venv/bin/python ]; then
  if ! PY=$(find_python); then
    echo "Python 3.11 or newer is needed. Install it from https://www.python.org/downloads/ and run this again."
    exit 1
  fi
  echo "Creating the Python environment (.venv) with $PY ..."
  "$PY" -m venv .venv
fi

if ! cmp -s requirements.txt .venv/installed-requirements.txt; then
  echo "Installing the requirements (the first run takes a few minutes) ..."
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
  cp requirements.txt .venv/installed-requirements.txt
fi

echo "Starting the launch planner. Press Ctrl+C in this window to stop it."
exec .venv/bin/python -m streamlit run app.py "$@"
