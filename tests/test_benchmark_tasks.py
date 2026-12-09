"""Batch benchmarks need isolated processes and must reuse saved measurements."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.config import Config
from src import benchmarking


class BenchmarkTaskChecks(unittest.TestCase):
    def test_batch_isolates_each_missing_model_and_preserves_seed(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = Config(output=str(Path(temp) / "runs"))
            for seed, name in [(11, "teacher"), (11, "structured_25"), (22, "student_ce")]:
                directory = cfg.root / f"seed{seed}" / name
                directory.mkdir(parents=True)
                (directory / "done.json").write_text("{}")
            (cfg.root / "seed11/teacher/benchmark.json").write_text("{}")
            with patch.object(benchmarking.subprocess, "run") as run, patch.object(benchmarking, "collect_results"):
                benchmarking.benchmark_all(cfg)
            self.assertEqual(run.call_count, 2)
            calls = run.call_args_list
            names, seeds = [], []
            for call in calls:
                command = call.args[0]
                self.assertEqual(command[1:3], ["-m", "src.benchmarking"])
                self.assertTrue(call.kwargs["check"])
                names.append(command[command.index("--id") + 1])
                saved = json.loads(command[command.index("--config-json") + 1])
                seeds.append(saved["seed"])
                self.assertEqual(saved["output"], cfg.output)
            self.assertEqual(names, ["structured_25", "student_ce"])
            self.assertEqual(seeds, [11, 22])

    def test_worker_failure_explains_safe_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = Config(output=str(Path(temp) / "runs"))
            directory = cfg.root / "seed11/teacher"
            directory.mkdir(parents=True)
            (directory / "done.json").write_text("{}")
            with patch.object(benchmarking.subprocess, "run", side_effect=subprocess.CalledProcessError(2, "worker")):
                with self.assertRaisesRegex(RuntimeError, "Training checkpoints are preserved"):
                    benchmarking.benchmark_all(cfg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
