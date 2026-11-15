import json
from pathlib import Path
roots = [
    Path("logs/t31_benchmark/20261113T164226Z_90d9f85a"),
    Path("logs/t31_extension/20261113T173240Z_89ffb893"),
]
rows = []
for root in roots:
    for line in (root / "run_index.jsonl").read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if row["pattern"] in ("high", "burst", "saturated"):
                rows.append(row)
for pattern in ("high", "burst", "saturated"):
    print("\\n==", pattern, "==")
    for config in ("gpu_only_b1", "gpu_only_b4", "round_robin_b1",
                   "round_robin_b4", "resource_aware_b1", "resource_aware_b4"):
        group = sorted((r for r in rows if r["pattern"] == pattern and r["config"] == config),
                       key=lambda r: r["repeat"])
        print(config)
        for r in group:
            print("  r", r["repeat"], "P95", round(r["latency_p95_ms"], 2),
                  "throughput", round(r["throughput_jobs_s"], 2),
                  "jitter", round(r.get("replay_max_jitter_ms") or 0, 3),
                  "batch%", round(r["gpu_batched_job_pct"], 1))
