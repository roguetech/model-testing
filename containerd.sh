#!/usr/bin/env bash
# Manage the model-testing Postgres instance directly on containerd via `ctr`.
# No Docker, no docker-compose. Subcommands: up | down | status | logs | wipe.
#
# `ctr` typically requires root; the script auto-prepends sudo when needed.

set -euo pipefail

NS=model-testing
NAME=postgres
IMAGE=docker.io/library/postgres:16
PORT=5432

REPO_DIR=$(cd "$(dirname "$0")" && pwd)
DATA_DIR=$REPO_DIR/.containerd/pgdata
SCHEMA_HOST=$REPO_DIR/schema.sql
SCHEMA_DST=/docker-entrypoint-initdb.d/01-schema.sql

# Auto-detect whether ctr needs sudo (rootful containerd).
SUDO=
if ! ctr namespaces ls >/dev/null 2>&1; then
    SUDO="sudo"
fi
ctr_ns() { $SUDO ctr -n "$NS" "$@"; }
ctr_root() { $SUDO ctr "$@"; }

ensure_namespace() {
    if ! ctr_root namespaces ls 2>/dev/null | awk 'NR>1 {print $1}' \
            | grep -qx "$NS"; then
        ctr_root namespaces create "$NS"
    fi
}

ensure_image() {
    if ! ctr_ns images ls -q 2>/dev/null | grep -qx "$IMAGE"; then
        ctr_ns images pull "$IMAGE"
    fi
}

ensure_data_dir() {
    [ -d "$DATA_DIR" ] || mkdir -p "$DATA_DIR"
    # Postgres in the official image runs as uid 999.
    if [ "$(stat -c %u "$DATA_DIR")" != "999" ]; then
        $SUDO chown -R 999:999 "$DATA_DIR"
    fi
}

is_running() {
    ctr_ns tasks ls 2>/dev/null | awk 'NR>1 {print $1}' | grep -qx "$NAME"
}

cmd_up() {
    ensure_namespace
    ensure_image
    ensure_data_dir

    if is_running; then
        echo "$NAME is already running."
        return 0
    fi
    if ctr_ns containers ls -q 2>/dev/null | grep -qx "$NAME"; then
        ctr_ns containers rm "$NAME" >/dev/null
    fi

    ctr_ns run --detach \
        --net-host \
        --env "POSTGRES_USER=model_testing" \
        --env "POSTGRES_PASSWORD=model_testing" \
        --env "POSTGRES_DB=model_testing" \
        --mount "type=bind,src=$DATA_DIR,dst=/var/lib/postgresql/data,options=rbind:rw" \
        --mount "type=bind,src=$SCHEMA_HOST,dst=$SCHEMA_DST,options=rbind:ro" \
        "$IMAGE" "$NAME"

    echo -n "Waiting for Postgres on localhost:$PORT "
    for _ in $(seq 1 30); do
        if (echo >/dev/tcp/localhost/$PORT) 2>/dev/null; then
            echo " ready."
            return 0
        fi
        echo -n "."; sleep 1
    done
    echo
    echo "Started, but readiness probe timed out. Check: $0 logs"
    return 1
}

cmd_down() {
    if is_running; then
        ctr_ns tasks kill -s SIGTERM "$NAME" || true
        for _ in $(seq 1 10); do
            is_running || break
            sleep 1
        done
    fi
    ctr_ns tasks rm "$NAME" 2>/dev/null || true
    ctr_ns containers rm "$NAME" 2>/dev/null || true
    echo "Stopped."
}

cmd_status() {
    ctr_ns tasks ls 2>/dev/null
    echo
    if is_running; then
        echo "Running on localhost:$PORT"
    else
        echo "Not running."
    fi
}

cmd_logs() {
    # ctr has no `logs` — fall back to journalctl filtered by the namespace.
    journalctl -u containerd --since "1 hour ago" \
        | grep -E "$NAME|$NS" \
        || echo "(no logs in the last hour)"
}

cmd_wipe() {
    cmd_down
    if [ -d "$DATA_DIR" ]; then
        $SUDO rm -rf "$DATA_DIR"
        echo "Removed $DATA_DIR"
    fi
}

case "${1:-}" in
    up|start)        cmd_up ;;
    down|stop)       cmd_down ;;
    status|ps)       cmd_status ;;
    logs)            cmd_logs ;;
    wipe)            cmd_wipe ;;
    *)
        echo "Usage: $0 {up|down|status|logs|wipe}"
        exit 1 ;;
esac
