"""Synthetic end-to-end integration check. Not a scientific CIFAR experiment."""
import json
import os
import tempfile
import subprocess
import sys
from pathlib import Path
from dataclasses import replace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "tmp" / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
import torch
import compression_lab as lab

torch.set_num_threads(2)
root = Path(__file__).resolve().parent
(root / "tmp").mkdir(exist_ok=True)
checks = []
# This named temporary workspace is automatically removed after checking the pipeline.
with tempfile.TemporaryDirectory(prefix="workflow-", dir=root / "tmp") as temp:
    cfg = lab.Config(mode="smoke", output=str(Path(temp) / "smoke_runs"), device="cuda" if torch.cuda.is_available() else "cpu",
                     dense_epochs=1, recovery_epochs=5, warmup_epochs=0, batch_size=4)
    data = lab.Data(cfg)
    for run_id in ["teacher", "student_ce", "teacher_control", "oneshot_70", "iterative_90", "structured_50", "kd_T4_a0.5"]:
        lab.run_experiment(run_id, cfg, data)
        checks.append(run_id)
    # Fixed hyperparameters are an integration fixture ONLY, not a purported 12-run selection.
    lab.write_json(cfg.root / "kd-selection.json", dict(id="kd_T4_a0.5", T=4, alpha=.5, fixture=True))
    for run_id in ["hybrid_unstructured", "hybrid_structured", "student_ce_unstructured", "student_ce_structured", "student_ce_control",
                   "student_kd_unstructured", "student_kd_structured", "student_kd_control"]:
        lab.run_experiment(run_id, cfg, data)
        checks.append(run_id)
    # This exercises actual device timing, both batches, export and MAC analysis.
    config_path = Path(temp) / "smoke-config.json"
    from dataclasses import asdict
    lab.write_json(config_path, asdict(cfg))
    for run_id in ["teacher", "student_ce", "oneshot_70", "structured_50"]:
        # Match the documented fresh-process benchmarking protocol.
        subprocess.run([sys.executable, str(root / "compression_lab.py"), "benchmark", "--id", run_id,
                        "--config", str(config_path)], check=True, cwd=root)
    lab.analyze(cfg)
    lab.probability_examples(cfg)
    # Guard against accidental test-set access or deployment selection on fake data.
    try:
        lab.freeze_selection(cfg)
        raise AssertionError("Synthetic deployment selection should be refused")
    except RuntimeError as error:
        assert "synthetic" in str(error)
    try:
        lab.final_test(cfg)
        raise AssertionError("Test access before freezing should be refused")
    except RuntimeError as error:
        assert "Freeze" in str(error)
    images = list((cfg.root / "analysis").glob("*.png"))
    assert len(images) >= 10
    lab.write_json(root / "verification-workflow.json", dict(kind="synthetic integration checks, NOT measured CIFAR results",
        device=str(cfg.torch_device), torch=torch.__version__, experiment_branches_checked=checks,
        benchmarked=["teacher", "student_ce", "oneshot_70", "structured_50"], generated_plot_count=len(images),
        status="passed"))
print("End-to-end synthetic workflow checks passed; temporary checkpoints removed.")
