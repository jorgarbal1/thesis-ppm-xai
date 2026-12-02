#!/usr/bin/env bash
# Runs the explainer hyperparameter study as 4 processes over disjoint datasets (about equal work, ~7 GB each).
# Needs the tfm-ppm environment active. Processes start 60 s apart so their memory peaks do not coincide.
# Resumable: rerun it after any interruption. Extra arguments go to every process (e.g. --study-dir DIR).
cd "$(dirname "$0")/.." || exit 1
if pgrep -f "scripts/explainer_hparam_study.py" > /dev/null; then
    echo "the study is already running; stop it first" >&2
    exit 1
fi
LOGS=experiments/hparam_study/logs
mkdir -p "$LOGS"
first=1
for group in "bpic12_complete" "bpic20_permit" "bpic12_wc bpic12_a" "bpic17_complete bpic20_rfp"; do
    [ $first -eq 0 ] && sleep 60
    first=0
    name=$(echo "$group" | tr ' ' '+')
    nohup python scripts/explainer_hparam_study.py --datasets $group --threads 4 "$@" >> "$LOGS/$name.log" 2>&1 &
    echo "started $name (pid $!)"
done
wait
