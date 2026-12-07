"""Task commands must never start hidden training or download data on blocked runs."""
import contextlib
import io
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import Config
from src import experiments
from src.utils import write_json

ROOT = Path(__file__).resolve().parents[1]


class TaskChecks(unittest.TestCase):
    def test_missing_teacher_fails_before_download_or_writes(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = Config(mode="smoke", output=str(Path(temp) / "smoke_runs"), dense_epochs=1,
                         recovery_epochs=5, batch_size=4, warmup_epochs=0, device="cpu")
            with patch.object(experiments, "Data") as data, patch.object(experiments, "fit") as fit:
                with self.assertRaisesRegex(RuntimeError, "Complete these prerequisites first: teacher"):
                    experiments.run_experiment("oneshot_70", cfg)
                data.assert_not_called()
                fit.assert_not_called()
            self.assertFalse(cfg.root.exists())

    def test_kd_and_hybrid_prerequisites_are_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = Config(output=str(Path(temp) / "runs"))
            for run_id in ["kd_T4_a0.5", "hybrid_unstructured", "student_kd_structured"]:
                with patch.object(experiments, "Data") as data:
                    with self.assertRaisesRegex(RuntimeError, "No prerequisite training was started"):
                        experiments.run_experiment(run_id, cfg)
                    data.assert_not_called()

    def test_status_is_read_only_and_marks_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = Config(output=str(Path(temp) / "runs"))
            with patch.object(experiments, "Data") as data:
                rows = {r["id"]: r for r in experiments.task_status(cfg)}
                data.assert_not_called()
            self.assertFalse(cfg.root.exists())
            self.assertEqual(rows["teacher"]["status"], "ready")
            self.assertEqual(rows["oneshot_70"]["status"], "blocked")
            teacher = experiments.seed_dir(cfg, "teacher")
            teacher.mkdir(parents=True)
            (teacher / "last.pt").touch()
            rows = {r["id"]: r for r in experiments.task_status(cfg)}
            self.assertEqual(rows["teacher"]["status"], "resumable")
            (teacher / "best.pt").touch()
            write_json(teacher / "done.json", {})
            rows = {r["id"]: r for r in experiments.task_status(cfg)}
            self.assertEqual(rows["teacher"]["status"], "completed")
            self.assertEqual(rows["oneshot_70"]["status"], "ready")

    def test_every_task_script_exposes_help(self):
        names = ["prepare_data", "train_baselines", "run_pruning", "run_distillation",
                 "run_hybrids", "repeat_selected", "evaluate_models", "status"]
        for name in names:
            with self.subTest(script=name), patch.object(sys, "argv", [name, "--help"]):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    with self.assertRaises(SystemExit) as result:
                        runpy.run_path(str(ROOT / "scripts" / (name + ".py")), run_name="__main__")
                self.assertEqual(result.exception.code, 0)
                self.assertIn("--config", output.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
