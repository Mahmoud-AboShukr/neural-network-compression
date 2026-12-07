"""Show ready, blocked, resumable, and completed experiments without training."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts._common import parser, configure
from src.experiments import task_status


if __name__ == "__main__":
    p = parser(__doc__)
    cfg = configure(p.parse_args())
    print(f"Experiment status for seed {cfg.seed} in {cfg.root}\n")
    for row in task_status(cfg):
        reason = " | needs: " + ", ".join(row["missing"]) if row["status"] == "blocked" else ""
        print(f"{row['status']:10} {row['id']}{reason}")
