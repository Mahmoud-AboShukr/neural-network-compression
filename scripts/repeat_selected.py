"""Task 8: explicitly repeat the selected experiment list for one seed."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts._common import parser, execute
from src.experiments import repeat_selected, selected_repeat_ids


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--list", action="store_true", help="Show the planned experiment ids without training")
    args = p.parse_args()
    if args.seed not in [11, 22, 33]:
        p.error("Specify --seed 11, 22, or 33 explicitly")
    execute(p, args, selected_repeat_ids if args.list else lambda cfg: repeat_selected(cfg, seeds=[args.seed]))
