#!/usr/bin/env bash
set -euo pipefail
run_dir="/home/quyet/t04_github_upload/t14_precision_worktree/logs/t31_extension/20261113T173240Z_89ffb893"
plan="$run_dir/plan.json"
index="$run_dir/run_index.jsonl"
next=6
while grep -q '"status": "running"' "$plan"; do
  count=0
  if [[ -f "$index" ]]; then count=$(wc -l < "$index"); fi
  if (( count >= next )); then
    echo "T31_EXTENSION_PROGRESS $count/36"
    tail -n 1 "$index"
    next=$(((count / 6 + 1) * 6))
  fi
  sleep 10
done
count=0
if [[ -f "$index" ]]; then count=$(wc -l < "$index"); fi
echo "T31_EXTENSION_FINAL $count/36"
grep -E '"status"|"passed_trials"|"failed_trials"' "$plan"
