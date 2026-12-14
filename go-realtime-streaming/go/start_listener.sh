#!/bin/sh
# Start the waiting listener from /LKG/realtime-streaming/.

set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$HERE"

if [ -f listener.pid ]; then
    old=$(cat listener.pid)
    if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
        echo "listener already running"
        exit 0
    fi
fi

nohup python3 "$HERE/listener.py" >> "$HERE/listener.log" 2>&1 &
echo $! > "$HERE/listener.pid"
echo "listener started"
