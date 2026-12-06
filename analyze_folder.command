#!/bin/bash
# Double-click to batch-analyze every recording in a folder without the GUI.
# You pick a data folder; a "<folder>/omap_results" directory is created with
# one summary CSV and one PNG report per recording.

cd "$(dirname "$0")" || exit 1

PY=""
for c in python3 /opt/homebrew/bin/python3 /usr/local/bin/python3 /usr/bin/python3; do
    if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "Python 3 not found."; read -r -p "Press Return."; exit 1; }

if [ ! -d ".venv" ]; then
    "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
REQ_HASH=$(shasum requirements.txt 2>/dev/null | awk '{print $1}')
STAMP=".venv/.deps_hash"
if [ ! -f "$STAMP" ] || [ "$(cat "$STAMP" 2>/dev/null)" != "$REQ_HASH" ]; then
    echo "Installing / updating dependencies…"
    python -m pip install --upgrade pip >/dev/null 2>&1
    python -m pip install -r requirements.txt && echo "$REQ_HASH" > "$STAMP"
fi

# Ask the user to choose a data folder
FOLDER=$(osascript -e 'POSIX path of (choose folder with prompt "Choose the folder that contains the .rsh / .rsd recordings")' 2>/dev/null)
if [ -z "$FOLDER" ]; then
    echo "No folder selected."
    exit 0
fi
echo "Analyzing: $FOLDER"
python -m omap.cli "$FOLDER" --batch --out "$FOLDER/omap_results"
echo ""
echo "Done. Results are in: $FOLDER/omap_results"
open "$FOLDER/omap_results" 2>/dev/null
read -r -p "Press Return to close."
