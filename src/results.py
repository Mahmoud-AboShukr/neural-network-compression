"""Collect completed per-seed records into CSV."""
from __future__ import annotations

import csv
import json


def collect_results(cfg):
    rows = []
    for path in sorted(cfg.root.glob("seed*/*/done.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        bp = path.parent / "benchmark.json"
        if bp.exists():
            bm = json.loads(bp.read_text(encoding="utf-8"))
            row.update({k: v for k, v in bm.items() if not isinstance(v, dict)})
            for batch in [1, 128]:
                for k, v in bm.get(f"batch{batch}", {}).items():
                    row[f"b{batch}_{k}"] = json.dumps(v) if isinstance(v, list) else v
        for k, v in row.copy().items():
            if isinstance(v, (list, dict)):
                row[k] = json.dumps(v)
        rows.append(row)
    if rows:
        columns = sorted(set().union(*(r.keys() for r in rows)))
        with open(cfg.root / "metrics.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader(); writer.writerows(rows)
    return rows
