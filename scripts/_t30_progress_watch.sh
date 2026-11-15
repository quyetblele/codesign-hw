#!/usr/bin/env bash
set -euo pipefail
run_dir="/home/quyet/t04_github_upload/t14_precision_worktree/logs/t30_benchmark/20261113T155927Z_3768d654"
plan="$run_dir/plan.json"
index="$run_dir/run_index.jsonl"
next=30
while grep -q '"status": "running"' "$plan"; do
  count=0
  if [[ -f "$index" ]]; then count=$(wc -l < "$index"); fi
  if (( count >= next )); then
    echo "T30_PROGRESS $count/105"
    tail -n 1 "$index"
    next=$(((count / 10 + 1) * 10))
  fi
  sleep 10
done
count=0
if [[ -f "$index" ]]; then count=$(wc -l < "$index"); fi
echo "T30_FINAL_INDEX $count/105"
grep -E '"status"|"passed_trials"|"failed_trials"' "$plan"
