#!/bin/bash
# Replay the completed AR receipts while the next approved wave trains. Never create any new jobs.
set -euo pipefail
source "$HOME/projects/CAE-AI-Benchmark/Phase01/v2/env.sh"
root="$V/out/review10"
for ex in E03 E07 E10; do
    wave=bend
    if [[ $ex == E10 ]]; then wave=front; fi
    while [[ ! -e "$root/cae-main-$wave-v10/verified.json" ]]; do
        if [[ -e "$root/STOP" || -e "$root/issue.json" ]]; then exit 1; fi
        sleep 120
    done
    tag="p1_dynamic-meshgraphnet_ar-$ex-s41"
    if [[ ! -e "$root/ar/$tag/run.json" ]]; then
        nice -n 8 "$py" -Bu src/ar_diag10.py "$tag"
    fi
done
