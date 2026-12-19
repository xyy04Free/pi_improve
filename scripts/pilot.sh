#!/usr/bin/env bash
# First paired GPU study. Each phase exits before the next model is loaded.
set -euo pipefail
cd "$(dirname "$0")/.."
dir=${1:-runs/pilot}
llm=.venv-llm/bin/python
sim=.venv-sim/bin/python
mkdir -p "$dir"
export PYTHONUNBUFFERED=1
args=(--ids g08-canonical g08-en1 g08-zh1 s06-canonical s06-en1 s06-zh1 o07-canonical o07-en1 o07-zh1 --trials "${TRIALS:-1}")
for mode in plain structured; do
    cache="$dir/$mode.jsonl"
    if [[ ! -f "$cache" ]]; then
        "$llm" -m pi_improve.language --split test --mode "$mode" --output "$cache"
    fi
    "$sim" -m pi_improve.report --cache "$cache"
done
bash scripts/run.sh base "$dir/raw" "${args[@]}"
bash scripts/run.sh base "$dir/plain" --cache "$dir/plain.jsonl" "${args[@]}"
bash scripts/run.sh base "$dir/structured" --cache "$dir/structured.jsonl" "${args[@]}"
bash scripts/run.sh fixed "$dir/fixed" "${args[@]}"
bash scripts/run.sh adaptive "$dir/adaptive" "${args[@]}"
bash scripts/run.sh adaptive "$dir/combined" --cache "$dir/structured.jsonl" "${args[@]}"
"$sim" -m pi_improve.report "$dir"/{raw,plain,structured,fixed,adaptive,combined} | tee "$dir/report.md"
