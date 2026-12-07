"""Task 6: train one KD configuration, or select after the complete 12-run sweep."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts._common import parser, execute
from src.experiments import run_experiment, select_kd


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--temperature", type=int, choices=[1, 2, 4, 8])
    p.add_argument("--alpha", type=float, choices=[.25, .5, .75])
    p.add_argument("--select", action="store_true", help="Freeze best validation setting after all 12 KD runs")
    args = p.parse_args()
    if args.select:
        if args.temperature is not None or args.alpha is not None:
            p.error("Use --select on its own, without --temperature or --alpha")
        execute(p, args, select_kd)
    else:
        if args.temperature is None or args.alpha is None:
            p.error("Specify both --temperature and --alpha, or use --select")
        execute(p, args, lambda cfg: run_experiment(f"kd_T{args.temperature}_a{args.alpha:g}", cfg))
