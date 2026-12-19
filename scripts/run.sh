#!/usr/bin/env bash
# One policy process per run. Shut it down even when a rollout fails.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?usage: bash scripts/run.sh base|fixed|adaptive RUN_DIR [evaluate options]}
out=${2:?missing RUN_DIR}
shift 2
case "$mode" in base|fixed|adaptive) ;; *) exit 2 ;; esac
mkdir -p runs/logs
log=$(mktemp runs/logs/policy.XXXXXXXX)
port=${PORT:-8000}
sim=.venv-sim/bin/python
policy=.vendor/openpi/.venv/bin/python
export MUJOCO_GL=${MUJOCO_GL:-egl}
export NO_PROXY=127.0.0.1,localhost
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONUNBUFFERED=1
# Fail fast on an occupied port. Do not stop another process or use its policy.
"$sim" -c 'import socket,sys
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", int(sys.argv[1])))' "$port"
echo "Policy log: $log"
"$policy" -m pi_improve.serve --port "$port" --mode "$mode" --scale "${SCALE:-2}" --tau "${TAU:-0.25}" \
  --checkpoint "${CHECKPOINT:-gs://openpi-assets/checkpoints/pi05_libero}" >"$log" 2>&1 &
pid=$!
monitor=
cleanup() {
    if [[ -n "$monitor" ]]; then
        kill "$monitor" 2>/dev/null || true
        wait "$monitor" 2>/dev/null || true
    fi
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=timestamp,index,name,memory.used,utilization.gpu --format=csv -l 1 >"$log.gpu.csv" &
    monitor=$!
fi
deadline=$((SECONDS + ${STARTUP_TIMEOUT:-3600}))
until curl --noproxy '*' -fsS -m 3 "http://127.0.0.1:$port/healthz" >/dev/null 2>&1; do
    if ! kill -0 "$pid" 2>/dev/null || (( SECONDS >= deadline )); then
        tail -40 "$log" >&2
        exit 1
    fi
    sleep 2
done
"$sim" -m pi_improve.evaluate "$@" --backend policy --mode "$mode" --port "$port" --out "$out"
