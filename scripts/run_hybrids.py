"""Task 7: run one distillation-assisted recovery or student-history experiment."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts._common import parser, execute
from src.experiments import run_experiment, experiment_specs


if __name__ == "__main__":
    p = parser(__doc__)
    ids = [s["id"] for s in experiment_specs().values() if s["family"] in {"hybrid", "student_prune"}]
    p.add_argument("--id", required=True, choices=ids)
    args = p.parse_args()
    execute(p, args, lambda cfg: run_experiment(args.id, cfg))
