#!/bin/sh
# Signal the listener to quit and restore the stock player.

set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$HERE"

if [ -f listener.pid ]; then
    pid=$(cat listener.pid)
    if [ -n "$pid" ]; then
        kill "$pid" 2>/dev/null || true
        sleep 1
        kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f listener.pid
fi

if command -v systemctl >/dev/null 2>&1; then
    systemctl start odradeck >/dev/null 2>&1 || true
fi

echo "listener stopped"
