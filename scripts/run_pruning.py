"""Tasks 4-5: run exactly one pruning method and removal target."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts._common import parser, execute
from src.experiments import run_experiment


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--method", required=True, choices=["oneshot", "iterative", "structured"])
    p.add_argument("--amount", type=int, required=True, help="Percent removed, e.g. 70 or 50")
    args = p.parse_args()
    allowed = {"oneshot": [30, 50, 70, 90, 95], "iterative": [70, 90, 95], "structured": [25, 50, 75]}
    if args.amount not in allowed[args.method]:
        p.error(f"--amount for {args.method} must be one of {allowed[args.method]}")
    execute(p, args, lambda cfg: run_experiment(f"{args.method}_{args.amount}", cfg))
