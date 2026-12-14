#!/bin/sh
# Stop the Go listener, restore the stock player, and close the SSH session.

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
    echo "Stop the listener on the Go with: sh /LKG/realtime-streaming/stop_listener.sh" >&2
    exit 1
}

if [ "$#" -eq 1 ] || [ "$#" -gt 2 ]; then
    usage
fi

if ! resolve_go_target "$HERE" "${1-}" "${2-}"; then
    usage
fi

if ! command -v ssh >/dev/null 2>&1; then
    fail "ssh was not found."
fi
if ! go_ssh_key_ok; then
    fail "SSH key was not found."
fi

if ! run_go_ssh "$HERE" "sh /LKG/realtime-streaming/stop_listener.sh"; then
    fail "Could not stop the Go listener."
fi

echo "Go listener stopped."
