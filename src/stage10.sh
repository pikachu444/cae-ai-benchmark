#!/bin/bash
# Only data readiness. The main controller alone can submit GPU work.
set -euo pipefail
source "$HOME/projects/CAE-AI-Benchmark/Phase01/v2/env.sh"
api="$HOME/.local/share/pipx/venvs/kaggle/bin/python"
root="$V/out/review10"
function check_stop_markers() {
    if [[ -e "$root/STOP" || -e "$B/out/field10/STOP" ]]; then exit 2; fi
}
function wait_for_artifact() {
    while [[ ! -f "$1" ]]; do check_stop_markers; sleep 90; done
    check_stop_markers
}
function wait_for_free_memory() {
    while (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) < $1 )); do
        check_stop_markers
        sleep 60
    done
}
function package_data() {
    check_stop_markers
    PYTHONPATH=src nice -n 12 "$api" -Bu src/data10.py "$1"
}
if [[ $1 == "products" ]]; then
    for name in thermal housing phone; do
        folder="$root/$name"
        case "$name" in
            thermal) ex=E8 ;;
            housing) ex=E9 ;;
            phone)
                ex=09
                folder="$B/out/neural10/phone"
                wait_for_artifact "$B/out/phone10/complete.json"
                if [[ ! -f "$folder/ready.json" ]]; then
                    wait_for_free_memory 5600000
                    nice -n 12 "$py" -Bu src/packsolid10.py 09
                fi ;;
        esac
        wait_for_artifact "$folder/ready.json"
        if [[ ! -f "$folder/approved_inputs.json" ]]; then
            if [[ "$name" == phone ]]; then wait_for_free_memory 7600000
            else wait_for_free_memory 4300000; fi
            nice -n 7 "$py" -Bu src/probe_solid10.py "$ex"
        fi
        wait_for_artifact "$folder/approved_inputs.json"
        package_data "$name"
    done
elif [[ $1 == "shells" ]]; then
    for ex in 01 02; do
        name=side
        if [[ $ex == 02 ]]; then name=beam; fi
        while [[ $(find "$B/out/field10" -name "G$ex*.json" | wc -l) -lt 40 ]]; do
            check_stop_markers
            sleep 120
        done
        for id in "$B/out/field10/G$ex"*.json; do
            wait_for_artifact "$B/out/neural10/decks$ex/$(basename "$id" .json).pt"
        done
        if [[ ! -f "$B/out/neural10/$name/ready.json" ]]; then
            wait_for_free_memory 4600000
            nice -n 10 "$py" -Bu src/packcollision10.py fields "$ex"
        fi
        package_data "$name"
    done
else exit 1; fi
