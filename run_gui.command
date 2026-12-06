#!/bin/bash
# Double-click this file in Finder to launch OMap-Mac.
# First run creates a local Python environment and installs dependencies;
# later runs start immediately.

cd "$(dirname "$0")" || exit 1

echo "=============================================="
echo "  OMap-Mac V4  —  Optical Mapping Analyzer (.rsd)"
echo "=============================================="

# Locate a Python 3 interpreter
PY=""
for c in python3 /opt/homebrew/bin/python3 /usr/local/bin/python3 /usr/bin/python3; do
    if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
    echo "ERROR: Python 3 was not found."
    echo "Install it from https://www.python.org/downloads/ then try again."
    read -r -p "Press Return to close."
    exit 1
fi
echo "Using Python: $($PY --version 2>&1)"

# Create the virtual environment on first launch
if [ ! -d ".venv" ]; then
    echo "First-time setup: creating environment (this can take a few minutes)…"
    "$PY" -m venv .venv || { echo "venv creation failed"; read -r -p "Press Return."; exit 1; }
fi

# shellcheck disable=SC1091
source .venv/bin/activate

# Install dependencies on first run, and again whenever requirements.txt
# changes (the stamp stores a checksum, not just a "done" flag).
REQ_HASH=$(shasum requirements.txt 2>/dev/null | awk '{print $1}')
STAMP=".venv/.deps_hash"
if [ ! -f "$STAMP" ] || [ "$(cat "$STAMP" 2>/dev/null)" != "$REQ_HASH" ]; then
    echo "Installing / updating dependencies…"
    python -m pip install --upgrade pip >/dev/null 2>&1
    if python -m pip install -r requirements.txt; then
        echo "$REQ_HASH" > "$STAMP"
        rm -f ".venv/.deps_installed"      # retire the old-style marker
    else
        echo "Dependency installation failed. Check your internet connection."
        read -r -p "Press Return to close."
        exit 1
    fi
fi

echo "Launching…"
python -m omap "$@"
STATUS=$?
if [ $STATUS -ne 0 ]; then
    echo "The application exited with an error (code $STATUS)."
    read -r -p "Press Return to close."
fi
