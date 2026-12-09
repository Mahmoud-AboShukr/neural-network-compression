# Neural Network Compression

**Pruning, knowledge distillation, and deployment benchmarking on CIFAR-100.**

This project investigates how to reduce an image classifier's storage and inference cost while preserving predictive accuracy. I compare sparse networks, physically smaller networks, and compact students trained with a larger teacher, using controlled experiments to distinguish parameter reduction from measured runtime improvements.

The implementation combines a documented Jupyter notebook with a reusable PyTorch experiment engine for training, compression, checkpoint recovery, benchmarking, and analysis of accuracy-cost trade-offs.

**Author:** [Mahmoud Abo Shukr](https://github.com/Mahmoud-AboShukr)

## Project status

The experiment pipeline is implemented. Numerical tests, task prerequisite checks, default notebook execution, and synthetic integration checks have passed, including GPU execution, pruning recovery, distillation, checkpoint resume, benchmarking, and plot generation.

The full CIFAR-100 training campaign has not been completed. Current verification artifacts demonstrate execution; they do not establish trained-model accuracy or compression performance.

## Methods

| Component | Approach |
|---|---|
| Dense baselines | CIFAR-adapted ResNet-34 teacher and narrow ResNet-18 student |
| Unstructured pruning | Global magnitude pruning at 30%, 50%, 70%, 90%, and 95% eligible sparsity |
| Iterative pruning | Five prune-recover rounds targeting 70%, 90%, or 95% sparsity |
| Structured pruning | Physical removal of 25%, 50%, or 75% of each residual block's intermediate channels |
| Knowledge distillation | Temperature-scaled logit KL divergence combined with supervised cross-entropy |
| Hybrid compression | Distillation-assisted pruning recovery and pruning of distilled students |
| Deployment analysis | Accuracy, dense MACs, serialized size, measured latency, memory, and Pareto fronts |

Unstructured masks remain fixed during recovery. Structured pruning preserves residual addition dimensions and is verified against a reference with removed intermediate activations masked after batch normalization and ReLU. Distillation uses a frozen teacher on the same augmented images as the student, with checks that teacher gradients and batch-normalization statistics remain unchanged.

## Experimental design

- **Dataset:** CIFAR-100, with a fixed stratified 45,000/5,000 training/validation split using seed 42. The 10,000-image test set is reserved until model selection is frozen.
- **Teacher:** ResNet-34 with stage widths 64, 128, 256, and 512.
- **Student:** ResNet-18 with stage widths 32, 64, 128, and 256.
- **Architecture:** 3x3 stride-1 stem, no initial max pooling, and a 100-class head.
- **Training:** random initialization; SGD with momentum 0.9 and weight decay 0.0005; training-only normalization statistics, random crop, and horizontal flip.
- **Schedules:** 200 epochs for dense and distilled models; 40 epochs for compression recovery.
- **Distillation grid:** temperatures 1, 2, 4, and 8; weights 0.25, 0.5, and 0.75.
- **Uncertainty:** selected configurations repeated with training seeds 11, 22, and 33; sample standard deviations and paired accuracy differences reported across seeds.

The default configuration uses batch size 64, dense initial learning rate 0.05, and recovery learning rate 0.01. Dense training uses five warm-up epochs followed by cosine decay. Recovery uses cosine decay without warm-up. Core experiments use FP32 eager execution.

## Repository structure

| File | Purpose |
|---|---|
| [compression_lab.ipynb](compression_lab.ipynb) | Main notebook: explanations, derivation, implementation, experiment controls, and analysis |
| [compression_lab.py](compression_lab.py) | Compatibility imports and legacy command-line entry point |
| [src/](src/) | Reusable modules for data, models, training, pruning, distillation, benchmarking, and analysis |
| [scripts/](scripts/) | Independent task commands that load saved prerequisites |
| [configs/full.json](configs/full.json) | Full CIFAR-100 experiment settings |
| [configs/smoke.json](configs/smoke.json) | Short synthetic execution checks |
| [tests/test_compression.py](tests/test_compression.py) | Numerical, architecture, pruning, and resume tests |
| [verify_notebook.py](verify_notebook.py) | Notebook validation and execution with default controls |
| [verify_workflow.py](verify_workflow.py) | Synthetic integration checks across experiment families |
| [estimate_training_time.py](estimate_training_time.py) | Local GPU throughput measurement and runtime extrapolation |
| [training-time-estimate.json](training-time-estimate.json) | Recorded hardware-specific timing estimate |
| [verification-workflow.json](verification-workflow.json) | Synthetic integration verification summary |
| [build_notebook.py](build_notebook.py) | Regenerates the notebook from the shared implementation and explanations |
| [compression_lab.pdf](compression_lab.pdf) | Original experimental specification |

The implementation is organized as:

```text
src/
  config.py, utils.py, data.py, downloads.py
  models.py, checkpoints.py, training.py
  pruning.py, distillation.py, experiments.py
  benchmarking.py, results.py, selection.py, analysis.py, cli.py
scripts/
  prepare_data.py, train_baselines.py
  run_pruning.py, run_distillation.py, run_hybrids.py
  repeat_selected.py, evaluate_models.py, status.py
configs/
tests/
compression_lab.ipynb
```

Train through the task scripts; use the notebook for explanations, numerical checks, and inspecting saved results. Existing checkpoint directories, configurations, and legacy commands remain compatible.

## Installation

Clone the repository and enter its directory. The commands below use Windows Command Prompt and Python 3.10 or 3.11.

```cmd
git clone https://github.com/Mahmoud-AboShukr/neural-network-compression.git
cd neural-network-compression
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-torch-cuda.txt
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
.venv\Scripts\activate
```

The pinned GPU environment uses PyTorch 2.5.1, torchvision 0.20.1, and CUDA 12.1 wheels. Installation variants are documented in [PyTorch's previous-version instructions](https://pytorch.org/get-started/previous-versions/). For CPU execution, replace the PyTorch installation command with:

```cmd
.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
```

Direct dependencies are pinned in `requirements.txt`. The environment command records the resolved packages in `runs/environment-lock.txt`, alongside hardware and software identifiers.

CIFAR-100 downloads use the `certifi` CA bundle for their HTTPS connection, avoiding an expired-chain error that can occur with Python's default Windows certificate store. Certificate and hostname verification remain enabled. Bounded byte-range requests support resuming interrupted transfers. The full archive is checked against torchvision's expected checksum before extraction, and valid local files are reused.

## Open the notebook

From the repository directory:

```cmd
.venv\Scripts\python.exe -m jupyterlab compression_lab.ipynb
```

Select your project environment kernel (`.venv` or `.venv-compression`). The notebook imports `src/`, records the environment, and performs numerical checks. It does not launch training. Enable `RUN_ANALYSIS` only when saved experiment results are available.

## Verify the implementation

```cmd
.venv\Scripts\python.exe -m unittest discover -s tests -v
python scripts/train_baselines.py --model student --config configs/smoke.json
python scripts/evaluate_models.py benchmark --id student_ce --config configs/smoke.json
```

Synthetic runs use shortened schedules and a separate `smoke_runs/` directory. They do not download CIFAR-100 or provide evidence of model quality.

## Complete the project task by task

Run commands from the repository root with your virtual environment activated. If you created the newer environment, activate it with `.venv-compression\Scripts\activate`; otherwise use `.venv\Scripts\activate`.

Each training command runs exactly one experiment and saves to `runs/seed11/<experiment>/`. It never trains a missing prerequisite automatically. If a teacher or selected student is missing, the command stops before loading data and tells you what to finish first.

### Task 1: Prepare data and inspect progress

```cmd
python scripts/prepare_data.py
python scripts/status.py
```

This records the environment, downloads CIFAR-100, and saves the fixed split and normalization statistics. The test set remains reserved for final evaluation. Status lists `ready`, `blocked`, `resumable`, `completed`, and `frozen` experiments without starting training.

### Task 2: Train and save the teacher

```cmd
python scripts/train_baselines.py --model teacher
```

Wait for completion. The selected checkpoint is `runs/seed11/teacher/best.pt`.

### Task 3: Train and save the supervised student

```cmd
python scripts/train_baselines.py --model student
```

The selected checkpoint is `runs/seed11/student_ce/best.pt`. This task is independent of teacher training; later pruning and distillation commands load the saved models.

### Task 4: Unstructured pruning and its recovery control

Run one target at a time:

```cmd
python scripts/train_baselines.py --model teacher-control
python scripts/run_pruning.py --method oneshot --amount 70
python scripts/run_pruning.py --method iterative --amount 90
```

For the complete unstructured grid, explicitly repeat one-shot targets 30, 50, 70, 90, and 95, and iterative targets 70, 90, and 95. Completed targets are reused.

### Task 5: Structured pruning

```cmd
python scripts/run_pruning.py --method structured --amount 50
```

Repeat with `--amount 25` and `--amount 75` for the complete structured grid. Each target starts from the original saved teacher, rather than a previously pruned model.

### Task 6: Knowledge distillation

Train one configuration:

```cmd
python scripts/run_distillation.py --temperature 4 --alpha 0.5
```

The complete grid contains all combinations of temperatures 1, 2, 4, and 8 with weights 0.25, 0.5, and 0.75. You can run each command separately, or explicitly launch the grid from interactive Command Prompt:

```cmd
for %T in (1 2 4 8) do for %A in (0.25 0.5 0.75) do python scripts/run_distillation.py --temperature %T --alpha %A
```

After all 12 configurations finish, freeze the highest-validation setting:

```cmd
python scripts/run_distillation.py --select
```

Selection requires the full grid; one demonstration run does not count as a completed hyperparameter study. In a `.bat` file, use `%%T` and `%%A` instead of `%T` and `%A`.

### Task 7: Hybrid compression

After KD selection and the corresponding CE pruning recoveries are complete:

```cmd
python scripts/run_hybrids.py --id hybrid_unstructured
python scripts/run_hybrids.py --id hybrid_structured
```

These recover the same immediately pruned checkpoints used by `oneshot_70` and `structured_50`, using distillation instead of CE. Run the student-history experiments separately:

```cmd
python scripts/run_hybrids.py --id student_ce_unstructured
python scripts/run_hybrids.py --id student_ce_structured
python scripts/run_hybrids.py --id student_ce_control
python scripts/run_hybrids.py --id student_kd_unstructured
python scripts/run_hybrids.py --id student_kd_structured
python scripts/run_hybrids.py --id student_kd_control
```

### Task 8: Repeat selected configurations

Every individual task accepts `--seed 22` or `--seed 33`. To repeat one experiment at a time, use the same commands above with that seed, completing its teacher and student prerequisites first.

Alternatively, inspect and explicitly run the selected experiment list for one seed:

```cmd
python scripts/repeat_selected.py --seed 22 --list
python scripts/repeat_selected.py --seed 22
python scripts/repeat_selected.py --seed 33
```

This explicitly requested sequence includes that seed's dense baselines and relevant controls. It reuses the seed-11 KD hyperparameter choice and does not rerun the entire grid. Inspect progress for a seed with `python scripts/status.py --seed 22`.

### Task 9: Benchmark, analyze, freeze, and test

Use a fresh terminal process on an otherwise idle GPU. Benchmark one completed model, or explicitly benchmark all completed models across seeds:

```cmd
python scripts/evaluate_models.py benchmark --id teacher
python scripts/evaluate_models.py benchmark --all
python scripts/evaluate_models.py analyze
python scripts/evaluate_models.py probabilities
python scripts/evaluate_models.py freeze
python scripts/evaluate_models.py test
python scripts/evaluate_models.py analyze
```

Benchmarking uses exported models, device-resident synthetic inputs, disabled gradients, FP32, and eager execution. Batch sizes 1 and 128 are measured separately, excluding data loading and host-to-device transfer. Timing uses 50 warm-up iterations, 200 measurements, and three repeated timing runs.

`benchmark --all` launches each unmeasured model in a fresh process so CUDA workspaces from earlier models cannot affect the next model's memory baseline. Existing benchmark files are reused; rerunning the command continues missing measurements without retraining.

The analysis records total and nonzero parameters, dense convolution/linear MACs, serialized FP32 bytes, median and run-level p95 latency, throughput, and baseline/peak allocated memory. Training time and peak training memory are separate. Pruned zeros remain dense unless a separate sparse representation is introduced.

Deployment choices use seed-11 validation results:

1. Highest accuracy subject to both half the teacher's dense MACs and half its serialized size.
2. Lowest batch-1 latency within two percentage points of teacher accuracy.

`selection.json` freezes the choices and checkpoint hashes before final test access. Required repeated configurations must include all three seeds. Infeasible compression constraints are reported with a nearby alternative; test results are not used to retune configurations.

## Save, stop, and resume

Each experiment directory contains:

- `initial.pt`: starting weights before recovery or training.
- `last.pt`: last completed epoch, including optimizer momentum, for resuming.
- `best.pt`: highest-validation checkpoint, used by later tasks.
- `done.json`: completion record, written after training and result export finish.
- `history.json`: epoch-level training and validation measurements.

You can close Python or restart your computer between completed tasks. To interrupt training, use Ctrl+C. Rerun the same command and configuration to resume from the last completed epoch; an interrupted epoch is rerun. Completed runs are reused. Iterative checkpoint selection only considers the final-mask round.

Use a new output directory when changing an experiment configuration. Avoid concurrent notebook and command-line writes to the same experiment directory. Configurations and output paths are interpreted relative to the repository root by the task scripts.

The compatibility entry point `python compression_lab.py ...` remains available, including explicitly requested `group` commands. Individual runs through it also refuse to train missing prerequisites.

## Generated outputs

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
    pruning-tolerance.csv, metrics-with-ratios.csv
    *-pareto.csv, *.png
```

Plots include pruning damage and recovery, per-layer sparsity, distillation hyperparameter accuracy, learning curves, teacher/student probability distributions, and accuracy versus latency, model size, and MACs. Repeated configurations include across-seed uncertainty.

Datasets, virtual environments, generated training outputs, and temporary files are excluded from Git.

## Compute requirements and limitations

Short throughput measurements on an **NVIDIA GeForce RTX 3050 Ti Laptop GPU with 4 GB VRAM** project approximately **71 hours for the initial 34 experiments** and **120 hours including the implemented selected-seed repeats**. These estimates use batch size 64 and FP32, extrapolating from synthetic CIFAR-sized images with the data-transformation pipeline, validation, and checkpoint writes. They are timing estimates, not completed training results. Sustained thermals, power settings, background activity, and storage synchronization can change wall-clock time.

GPU latency is hardware-specific, and fewer MACs or more zero weights do not guarantee faster inference. Three training seeds provide limited uncertainty information. Any shortened schedules or reduced experiment grids should be identified explicitly when reporting results.

Stage-output dependency-graph pruning, feature-based distillation, sparse serialization, and hardware-specific sparse kernels are possible extensions and are not implemented in the current pipeline.

To regenerate the notebook after editing the shared engine:

```cmd
python build_notebook.py
```

The builder generates a notebook that imports the shared modules; it does not duplicate their implementation. Regeneration replaces notebook cells and clears saved outputs, so retain an executed copy if needed.

## References

- Hinton, Vinyals, and Dean. [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531), 2015.
- Han et al. [Learning both Weights and Connections for Efficient Neural Networks](https://arxiv.org/abs/1506.02626), 2015.
- Li et al. [Pruning Filters for Efficient ConvNets](https://arxiv.org/abs/1608.08710), 2017.
- Fang et al. [DepGraph: Towards Any Structural Pruning](https://arxiv.org/abs/2301.12900), 2023.
- PyTorch: [Pruning tutorial](https://pytorch.org/tutorials/intermediate/pruning_tutorial.html) and [KLDivLoss documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html).
