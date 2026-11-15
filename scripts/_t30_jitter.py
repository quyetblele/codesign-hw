import json, statistics
from collections import defaultdict
from pathlib import Path
for root in (
    Path("logs/t30_benchmark/20261113T155927Z_3768d654"),
    Path("logs/t30_extension/20261113T162255Z_ba597bf7"),
):
    rows=[json.loads(x) for x in (root/"run_index.jsonl").read_text().splitlines() if x.strip()]
    print("\\n",root)
    for pattern in sorted({r["pattern"] for r in rows}):
        values=[r["replay_max_jitter_ms"] for r in rows if r["pattern"]==pattern and r.get("replay_max_jitter_ms") is not None]
        print(pattern, "n",len(values),"median",round(statistics.median(values),3),
              "max",round(max(values),3),
              ">5ms",sum(x>5 for x in values),">10ms",sum(x>10 for x in values),
              ">20ms",sum(x>20 for x in values))
