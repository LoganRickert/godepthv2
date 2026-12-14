#!/bin/sh
# Open the host streaming window from this folder's Python venv.

set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$HERE"

if [ -x "$HERE/.venv/bin/python" ]; then
    PYTHON="$HERE/.venv/bin/python"
elif [ -x "$HERE/.venv/Scripts/python.exe" ]; then
    PYTHON="$HERE/.venv/Scripts/python.exe"
else
    echo "Python venv was not found. Create .venv and install the packages first." >&2
    exit 1
fi

exec "$PYTHON" -m go_realtime_streaming.gui "$@"
