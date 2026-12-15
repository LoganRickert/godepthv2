#!/bin/sh
# Copy the Go listener files to /LKG/realtime-streaming/ over SSH.

set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
# shellcheck disable=SC1091
. "$HERE/go_ssh.sh"

usage() {
    echo "usage: $0 [<ssh-user> <go-ip>]" >&2
    echo "Set GO_USER and GO_IP in .env, or pass both arguments." >&2
    exit 1
}

fail() {
    echo "$1" >&2
    echo "Copy go/ onto the SD card or USB stick as /LKG/realtime-streaming/ if SSH is unavailable." >&2
    echo "Start and stop can also be done on the Go itself." >&2
    exit 1
}

if [ "$#" -eq 1 ] || [ "$#" -gt 2 ]; then
    usage
fi

if ! resolve_go_target "$HERE" "${1-}" "${2-}"; then
    usage
fi

SRC="$HERE/go"

if ! command -v ssh >/dev/null 2>&1; then
    fail "ssh was not found."
fi
if ! command -v scp >/dev/null 2>&1; then
    fail "scp was not found."
fi
if ! go_ssh_key_ok; then
    fail "SSH key was not found."
fi

if ! run_go_ssh "$HERE" "mkdir -p /LKG/realtime-streaming"; then
    fail "Could not reach the Go or SSH login failed."
fi

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
stage_go_upload "$SRC" "$STAGE"

if ! run_go_scp "$HERE" "$STAGE/listener.py" "$STAGE/display.py" "$STAGE/reconstruct.py" "$STAGE/align32.so" "$STAGE/align64.so" "$STAGE/protocol.py" "$STAGE/config.json" "$STAGE/start_listener.sh" "$STAGE/stop_listener.sh" "$STAGE/README.md" "$USER_NAME@$GO_IP:/LKG/realtime-streaming/"; then
    fail "Could not copy the listener files."
fi

echo "Uploaded listener files to /LKG/realtime-streaming/"
