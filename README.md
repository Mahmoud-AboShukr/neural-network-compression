# Neural network compression lab

Start with **compression_lab.ipynb**. It contains the explanations, derivation, implementation and
experiment controls. `compression_lab.py` has the same implementation for command-line runs.
`compression_lab.pdf` is the original assignment. No trained accuracy or latency is claimed until
the real CIFAR-100 experiments have run.

## Open the notebook on this Windows machine

In PowerShell:

```powershell
cd 'C:\Users\acer\OneDrive\Desktop\projects\TP'
.\.venv\Scripts\python.exe -m jupyterlab compression_lab.ipynb
```

Use the local `.venv` Python kernel. Running all cells with the default switches only defines the
code, records the environment and performs small numerical checks. It does not launch training.

If recreating the environment (Python 3.10/3.11 recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-torch-cuda.txt
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The reproducible baseline uses PyTorch 2.5.1 + torchvision 0.20.1, CUDA 12.1 wheels, as documented
in [PyTorch's previous-version instructions](https://pytorch.org/get-started/previous-versions/).
For a CPU machine replace the first install with:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
```

Direct notebook/analysis dependencies are pinned in `requirements.txt`; the complete resolved
environment is written by the environment command to `runs/environment-lock.txt`.
The CUDA wheel includes its runtime; the reported CUDA version in `nvidia-smi` is the driver's
supported maximum and need not equal `torch.version.cuda`.

## Smoke checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe compression_lab.py run --id student_ce --config configs/smoke.json
.\.venv\Scripts\python.exe compression_lab.py benchmark --id student_ce --config configs/smoke.json
```

Smoke runs use synthetic data, tiny datasets and shortened schedules, in `smoke_runs/` only.
Their accuracy, timings and plots are execution checks, not project measurements.

## Full study, in order

All commands below use `configs/full.json` by default. You can also use notebook switches instead.
Do not run CLI and notebook writers concurrently against the same experiment directory.

```powershell
.\.venv\Scripts\python.exe compression_lab.py environment
.\.venv\Scripts\python.exe compression_lab.py group --group baselines
.\.venv\Scripts\python.exe compression_lab.py group --group pruning
.\.venv\Scripts\python.exe compression_lab.py group --group kd
.\.venv\Scripts\python.exe compression_lab.py select-kd
.\.venv\Scripts\python.exe compression_lab.py group --group hybrids
.\.venv\Scripts\python.exe compression_lab.py repeat-selected
```

Or run the initial 34 experiments with `compression_lab.py group --group all`. Repeats are separate.
Launch a single experiment with `compression_lab.py run --id oneshot_90` (or `--seed 22`).
Dependencies are created automatically if missing. The run ids are shown in notebook Section 7.

This is a substantial experiment campaign: dense and KD runs are 200 epochs; recovery is 40.
The detected RTX 3050 has 4 GB VRAM, below the brief's preferred 16 GB. The full config uses batch
64 (reported deviation), dense LR 0.05 and recovery LR 0.01, FP32 throughout. Do not compare this
training setup with a batch-128 run without reporting the change. Change output directory if
changing settings. Benchmark batch 128 is still measured separately and may fail with OOM.

Interrupt with Ctrl+C. Rerunning the same command resumes at the last completed epoch, restoring
optimizer momentum and reproducing that epoch's data/augmentation seed. Completed runs are reused.
Model selection uses best validation top-1; iterative selection only considers the final-mask round.

## Benchmark, analyze, freeze, then test

Use a fresh Python process/kernel and an otherwise idle GPU. Keep only the measured model on GPU.

```powershell
.\.venv\Scripts\python.exe compression_lab.py benchmark-all
.\.venv\Scripts\python.exe compression_lab.py analyze
.\.venv\Scripts\python.exe compression_lab.py probabilities
.\.venv\Scripts\python.exe compression_lab.py freeze
.\.venv\Scripts\python.exe compression_lab.py test
.\.venv\Scripts\python.exe compression_lab.py analyze
```

Deployment selection uses seed-11 validation, with deterministic tie breaking. Required repeated
configurations must have all three seeds. `selection.json` freezes configurations, deployment choices
and checkpoint hashes before final test loading. New experiments are refused after the freeze.
Do not retune on test results. A final test table and paired test differences are produced after
evaluation. Training/validation results remain clearly distinguished from test results.

## Output files

```text
runs/
  environment-<id>.json, environment-lock.txt
  split-seed42.npz, normalization.json
  kd-selection.json, selection.json
  metrics.csv, test-metrics.csv
  seed11/<experiment>/
    manifest.json, initial.pt, last.pt, best.pt
    immediate.json, history.json, done.json, layers.json
    export-state.pt, benchmark.json, mac-layers.json
  seed22/..., seed33/...
  analysis/
    summary.csv, test-summary.csv, paired-differences.csv
    metrics-with-ratios.csv, *-pareto.csv, *.png
```

The raw benchmark JSON retains all three timing medians and p95 values, batch-1/batch-128
throughput, baseline and absolute peak allocated memory. CSV stores checkpoint, configuration,
hardware and split identifiers. CPU runs label device and do not claim GPU-hours.

Retain the notebook, source, environment lock, configs, metrics, plots and selected checkpoints
for submission. The notebook gives a 6–8 page report plan and questions to answer with actual
measurements. It does not fabricate a completed report. Optional sparse serialization,
hardware-supported sparse kernels, stage-output dependency pruning and feature KD are not required
for the core workflow and are not implemented here.

To regenerate the notebook after editing the shared engine: `python build_notebook.py`. This
replaces its code/explanation cells and clears previous notebook outputs, so save an executed copy
first if you need to retain outputs.
