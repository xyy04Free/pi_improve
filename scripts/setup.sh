#!/usr/bin/env bash
# Run from a Linux checkout. Nothing is installed into the system interpreter.
set -euo pipefail
cd "$(dirname "$0")/.."
export GIT_LFS_SKIP_SMUDGE=1

checkout() {
    local target=$1 url=$2 revision=$3
    if [[ ! -e "$target" ]]; then
        git init -q "$target"
        git -C "$target" remote add origin "$url"
    fi
    if [[ ! -d "$target/.git" || "$(git -C "$target" remote get-url origin)" != "$url" ]]; then
        echo "Unexpected checkout: $target" >&2
        exit 1
    fi
    if ! git -C "$target" rev-parse --verify HEAD >/dev/null 2>&1; then
        git -C "$target" fetch --depth 1 origin "$revision"
        git -C "$target" checkout -q --detach "$revision"
    fi
    [[ "$(git -C "$target" rev-parse HEAD)" == "$revision" ]] || {
        echo "Wrong version in $target. Use a clean checkout." >&2
        exit 1
    }
}

openpi() {
    checkout .vendor/openpi https://github.com/Physical-Intelligence/openpi.git 215abfb217dbac7d5f1273282331b9b1866c0479
}

setup_sim() {
    openpi
    git -C .vendor/openpi submodule update --init --depth 1 third_party/libero
    [[ -x .venv-sim/bin/python ]] || uv venv --python 3.11 .venv-sim
    uv pip install --python .venv-sim/bin/python --index https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu'
    uv pip install --python .venv-sim/bin/python -r requirements/sim.txt .vendor/openpi/packages/openpi-client
}

setup_policy() {
    openpi
    (cd .vendor/openpi && uv sync --python 3.11 --frozen --no-dev)
}

setup_llm() {
    [[ -x .venv-llm/bin/python ]] || uv venv --python 3.11 .venv-llm
    uv pip install --python .venv-llm/bin/python -r requirements/llm.txt
}

setup_cf() {
    checkout .vendor/vla-cf https://github.com/yuffish/VLA-CF.git 8280a500a01f7f7d45efe202cb416ca362aa8c1a
}

case "${1:-all}" in
    sim) setup_sim ;;
    policy) setup_policy ;;
    llm) setup_llm ;;
    cf) setup_cf ;;
    all) setup_sim; setup_cf; setup_policy; setup_llm ;;
    *) echo 'Usage: bash scripts/setup.sh [sim|policy|llm|cf|all]' >&2; exit 2 ;;
esac
