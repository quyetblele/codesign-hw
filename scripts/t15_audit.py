"""Independent raw-log verification for the entire T15 benchmark matrix."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from edge_scheduler.workload.manifest import WorkloadManifest
from t16_analyze import rows_from_run


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def audit_run(run: Path, manifest: WorkloadManifest, policy: str) -> dict:
    jobs = load_csv(run / "jobs.csv")
    replay = load_csv(run / "replay.csv")
    events = [json.loads(line) for line in (run / "events.jsonl").read_text(
        encoding="utf-8").splitlines() if line]
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    manifest_local = WorkloadManifest.load(run / "workload.json")
    expected = {item.job_id: item for item in manifest.items}
    errors = []
    if manifest_local.sha256 != manifest.sha256:
        errors.append("run did not save the required manifest")
    if not (len(jobs) == len(replay) == len(expected)):
        errors.append("wrong number of raw job/replay rows")
    if len({row["job_id"] for row in jobs}) != len(jobs):
        errors.append("duplicate jobs.csv IDs")
    if {row["job_id"] for row in jobs} != set(expected):
        errors.append("job IDs mismatch")
    if {row["job_id"] for row in replay} != set(expected):
        errors.append("replay IDs mismatch")
    active = set(config["prepared_devices"])
    if active != ({"cpu"} if policy == "cpu-only" else {"gpu"} if policy == "gpu-only" else {"cpu","gpu"}):
        errors.append("unexpected prepared devices")
    by_id = defaultdict(Counter)
    for ev in events:
        by_id[ev["job_id"]][ev["kind"]] += 1
    if len(events) != 4*len(expected):
        errors.append("incorrect number of event records")
    for job_id in expected:
        if by_id[job_id] != Counter({"ACCEPTED":1,"DISPATCHED":1,"STARTED":1,"COMPLETED":1}):
            errors.append(f"event lifecycle wrong for {job_id}")
            break
    if set(by_id) != set(expected):
        errors.append("extra/missing event job IDs")
    for row in jobs:
        item = expected.get(row["job_id"])
        if item is None:
            continue
        if row["model_id"] != item.model_id or row["input_ref"] != item.input_ref:
            errors.append("model/input mismatch")
            break
        if row["status"] != "COMPLETED" or row["error"] or row["device"] not in active:
            errors.append("failed/unassigned job in jobs.csv")
            break
        stamps = [float(row[x]) for x in (
            "arrival_time_s","dispatch_time_s","start_time_s","finish_time_s")]
        if stamps != sorted(stamps):
            errors.append("non-monotonic lifecycle timestamps")
            break
        if abs((stamps[-1]-stamps[0])-float(row["latency_s"])) > 1e-6:
            errors.append("latency duration does not match timestamps")
            break
    for row in replay:
        item = expected.get(row["job_id"])
        if item is None:
            continue
        if abs(float(row["planned_offset_s"])-item.arrival_offset_s) > 1e-6:
            errors.append("planned offset differs from manifest")
            break
    if summary.get("status") != "passed" or not summary["jobs"]["reconciled"]:
        errors.append("summary did not pass")
    if not (run / "resources.csv").stat().st_size > 256:
        errors.append("resource log empty")
    return {
        "run": str(run), "jobs": len(jobs), "replay": len(replay), "events": len(events),
        "resource_bytes": (run / "resources.csv").stat().st_size,
        "status": "passed" if not errors else "failed", "errors": errors,
    }


def audit_benchmark(root: Path) -> dict:
    plan, index = rows_from_run(root)
    findings = []
    for record in index:
        workload = WorkloadManifest.load(root / "manifests" / (record["pattern"]+".json"))
        original = Path(record["run_dir"])
        # Prefer the local relocated archive when present; preserve original logs.
        relative = original.relative_to(Path(index[0]["run_dir"]).parents[4])
        local = root / relative
        run = local if local.is_dir() else original
        findings.append(audit_run(run, workload, record["policy"]))
    bad = [r for r in findings if r["status"] != "passed"]
    return {
        "status": "passed" if not bad else "failed",
        "validated_runs": len(findings), "validated_jobs": sum(r["jobs"] for r in findings),
        "validated_events": sum(r["events"] for r in findings),
        "failed_runs": len(bad), "failures": bad,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark_run", type=Path)
    args = parser.parse_args()
    root = args.benchmark_run.resolve(strict=True)
    summary = audit_benchmark(root)
    (root / "audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if summary["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
