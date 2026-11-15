import csv, json
from collections import Counter
from pathlib import Path
root=Path("logs/t30_benchmark/20261113T155927Z_3768d654")
runs=[
"trials/saturated/repeat-03/gpu_only_b8",
"trials/low/repeat-03/resource_aware_b8",
"trials/high/repeat-03/resource_aware_b1",
]
for rel in runs:
    parent=root/rel
    run=next(parent.glob("*/summary.json")).parent
    summary=json.loads((run/"summary.json").read_text())
    with (run/"jobs.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    print("\\n",rel)
    print("summary batch size distribution",summary["jobs"].get("batch_size_distribution"))
    print("csv batch sizes",dict(Counter(x["batch_size"] for x in rows)))
    print("resources samples",summary["resources"].get("samples"))
    with (run/"resources.csv").open(newline="") as f:
        print("resource rows",sum(1 for _ in csv.DictReader(f)))
