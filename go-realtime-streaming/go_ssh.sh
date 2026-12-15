# Shared .env loading and SSH argument helpers for the Go scripts.

import_go_dotenv() {
    env_file=$1
    [ -f "$env_file" ] || return 0
    while IFS= read -r raw || [ -n "$raw" ]; do
        line=$(printf '%s' "$raw" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        [ -n "$line" ] || continue
        case $line in
            \#*) continue ;;
        esac
        case $line in
            *=*) ;;
            *) continue ;;
        esac
        key=${line%%=*}
        value=${line#*=}
        key=$(printf '%s' "$key" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        value=$(printf '%s' "$value" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        case $value in
            \"*\") value=${value#\"}; value=${value%\"} ;;
            \'*\') value=${value#\'}; value=${value%\'} ;;
        esac
        eval "current=\${$key-}"
        if [ -n "$current" ]; then
            continue
        fi
        export "$key=$value"
    done < "$env_file"
}

resolve_go_target() {
    here=$1
    user_arg=$2
    ip_arg=$3
    import_go_dotenv "$here/.env"
    USER_NAME=$user_arg
    if [ -z "$USER_NAME" ]; then
        USER_NAME=${GO_USER-}
    fi
    if [ -z "$ip_arg" ]; then
        GO_IP=${GO_IP-}
    else
        GO_IP=$ip_arg
    fi
    if [ -z "$USER_NAME" ] || [ -z "$GO_IP" ]; then
        return 1
    fi
    return 0
}

go_ssh_port() {
    if [ -n "${GO_SSH_PORT-}" ]; then
        printf '%s\n' "$GO_SSH_PORT"
    else
        printf '22\n'
    fi
}

enable_go_askpass() {
    here=$1
    if [ -z "${GO_PASSWORD-}" ]; then
        return 0
    fi
    SSH_ASKPASS="$here/go_ssh_askpass.sh"
    SSH_ASKPASS_REQUIRE=force
    DISPLAY=${DISPLAY:-unused}
    export SSH_ASKPASS SSH_ASKPASS_REQUIRE DISPLAY GO_PASSWORD
}

go_ssh_key_ok() {
    if [ -z "${GO_SSH_KEY-}" ]; then
        return 0
    fi
    [ -f "$GO_SSH_KEY" ]
}

run_go_ssh() {
    here=$1
    remote=$2
    enable_go_askpass "$here"
    set -- ssh -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new
    port=$(go_ssh_port)
    if [ "$port" != "22" ]; then
        set -- "$@" -p "$port"
    fi
    if [ -n "${GO_SSH_KEY-}" ]; then
        set -- "$@" -i "$GO_SSH_KEY" -o IdentitiesOnly=yes
    fi
    if [ ! -t 0 ] && [ -z "${GO_PASSWORD-}" ]; then
        set -- "$@" -o BatchMode=yes
    fi
    "$@" "$USER_NAME@$GO_IP" "$remote"
}

stage_go_upload() {
    src=$1
    stage=$2
    mkdir -p "$stage"
    for name in listener.py display.py reconstruct.py align32.so align64.so protocol.py config.json start_listener.sh stop_listener.sh README.md; do
        case $name in
            *.sh) tr -d '\r' < "$src/$name" > "$stage/$name" ;;
            *) cp "$src/$name" "$stage/$name" ;;
        esac
    done
}

run_go_scp() {
    here=$1
    shift
    enable_go_askpass "$here"
    operand_count=$#
    index=1
    while [ "$index" -le "$operand_count" ]; do
        eval "go_scp_op$index=\$$index"
        index=$((index + 1))
    done
    set -- scp -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new
    port=$(go_ssh_port)
    if [ "$port" != "22" ]; then
        set -- "$@" -P "$port"
    fi
    if [ -n "${GO_SSH_KEY-}" ]; then
        set -- "$@" -i "$GO_SSH_KEY" -o IdentitiesOnly=yes
    fi
    if [ ! -t 0 ] && [ -z "${GO_PASSWORD-}" ]; then
        set -- "$@" -o BatchMode=yes
    fi
    index=1
    while [ "$index" -le "$operand_count" ]; do
        eval "set -- \"\$@\" \"\$go_scp_op$index\""
        index=$((index + 1))
    done
    "$@"
}
