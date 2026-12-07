"""Task 9: benchmark, analyze, freeze choices, or evaluate held-out test data."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts._common import parser, execute
from src.benchmarking import benchmark, benchmark_all
from src.analysis import analyze, probability_examples
from src.selection import freeze_selection, final_test


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("action", choices=["benchmark", "analyze", "probabilities", "freeze", "test"])
    target = p.add_mutually_exclusive_group()
    target.add_argument("--id", help="Completed experiment to benchmark for --seed")
    target.add_argument("--all", action="store_true", help="Benchmark every completed experiment across seeds")
    args = p.parse_args()
    if args.action == "benchmark":
        if not (args.id or args.all):
            p.error("benchmark requires --id or --all")
        action = benchmark_all if args.all else lambda cfg: benchmark(args.id, cfg)
    else:
        if args.id or args.all:
            p.error("--id and --all apply only to benchmark")
        action = {"analyze": analyze, "probabilities": probability_examples,
                  "freeze": freeze_selection, "test": final_test}[args.action]
    execute(p, args, action)
