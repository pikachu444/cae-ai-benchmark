#!/bin/bash
set -euo pipefail
source "$HOME/projects/CAE-AI-Benchmark/Phase01/v2/env.sh"
export PYTHONPATH="$V/src"
api="$HOME/.local/share/pipx/venvs/kaggle/bin/python"
root="$V/out/review10"
receipt="$root/cae-p1-expand-v10/verified.json"
while [[ ! -f "$receipt" ]]; do
    if [[ -f "$root/STOP" ]]; then exit 2; fi
    if ! tmux has-session -t '=cae-v2-expand10' 2>/dev/null && [[ ! -f "$receipt" ]]; then
        echo "Missing verified extension. No automatic retry."
        exit 3
    fi
    sleep 8
done
if [[ "${1:-}" != ar ]]; then "$api" -Bu src/dispatch10.py verify; fi
if [[ "${1:-}" == ar ]]; then
    source "$V/env.sh"
    exec nice -n 4 "$py" -Bu src/ar_diag10.py meshgraphnet_ar-E03-w1-0 meshgraphnet_ar-E07-w1-0 meshgraphnet_ar-E10-w1-0
fi
exec "$api" -Bu src/main10.py queue
