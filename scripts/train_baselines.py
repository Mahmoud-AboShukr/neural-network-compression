"""Tasks 2-3: train exactly one teacher, student, or teacher recovery control."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts._common import parser, execute
from src.experiments import run_experiment


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--model", required=True, choices=["teacher", "student", "teacher-control"])
    args = p.parse_args()
    ids = {"teacher": "teacher", "student": "student_ce", "teacher-control": "teacher_control"}
    execute(p, args, lambda cfg: run_experiment(ids[args.model], cfg))
