#!/usr/bin/env bash
set -euo pipefail
run_dir="/home/quyet/t04_github_upload/t14_precision_worktree/logs/t30_extension/20261113T162255Z_ba597bf7"
plan="$run_dir/plan.json"
index="$run_dir/run_index.jsonl"
next=7
while grep -q '"status": "running"' "$plan"; do
  count=0
  if [[ -f "$index" ]]; then count=$(wc -l < "$index"); fi
  if (( count >= next )); then
    echo "T30_EXTENSION_PROGRESS $count/28"
    tail -n 1 "$index"
    next=$(((count / 7 + 1) * 7))
  fi
  sleep 10
done
count=0
if [[ -f "$index" ]]; then count=$(wc -l < "$index"); fi
echo "T30_EXTENSION_FINAL $count/28"
grep -E '"status"|"passed_trials"|"failed_trials"' "$plan"
