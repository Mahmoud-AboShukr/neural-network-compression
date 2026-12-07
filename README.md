# Neural Network Compression

**Pruning, knowledge distillation, and deployment benchmarking on CIFAR-100.**

This project investigates how to reduce an image classifier's storage and inference cost while preserving predictive accuracy. I compare sparse networks, physically smaller networks, and compact students trained with a larger teacher, using controlled experiments to distinguish parameter reduction from measured runtime improvements.

The implementation combines a documented Jupyter notebook with a reusable PyTorch experiment engine for training, compression, checkpoint recovery, benchmarking, and analysis of accuracy-cost trade-offs.

**Author:** [Mahmoud Abo Shukr](https://github.com/Mahmoud-AboShukr)

## Project status

The experiment pipeline is implemented. Eight numerical tests, default notebook execution, and synthetic integration checks have passed, including GPU execution, pruning recovery, distillation, checkpoint resume, benchmarking, and plot generation.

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
| [compression_lab.py](compression_lab.py) | Shared experiment engine and command-line interface |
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

Existing filenames are retained so notebook generation and commands remain consistent.

## Installation

Clone the repository and enter its directory. The commands below use Windows Command Prompt and Python 3.10 or 3.11.

```cmd
git clone https://github.com/Mahmoud-AboShukr/neural-network-compression.git
cd neural-network-compression
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-torch-cuda.txt
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The pinned GPU environment uses PyTorch 2.5.1, torchvision 0.20.1, and CUDA 12.1 wheels. Installation variants are documented in [PyTorch's previous-version instructions](https://pytorch.org/get-started/previous-versions/). For CPU execution, replace the PyTorch installation command with:

```cmd
.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
```

Direct dependencies are pinned in `requirements.txt`. The environment command records the resolved packages in `runs/environment-lock.txt`, alongside hardware and software identifiers.

## Open the notebook

From the repository directory:

```cmd
.venv\Scripts\python.exe -m jupyterlab compression_lab.ipynb
```

Select the `.venv` Python kernel. The default controls define the code, record the environment, and perform numerical checks. Long training phases are disabled until enabled through the notebook's run switches.

## Verify the implementation

```cmd
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe compression_lab.py run --id student_ce --config configs/smoke.json
.venv\Scripts\python.exe compression_lab.py benchmark --id student_ce --config configs/smoke.json
```

Synthetic runs use shortened schedules and a separate `smoke_runs/` directory. They do not download CIFAR-100 or provide evidence of model quality.

## Run the experiments

The following sequence uses `configs/full.json`. CIFAR-100 is downloaded when real training is first requested.

```cmd
.venv\Scripts\python.exe compression_lab.py environment
.venv\Scripts\python.exe compression_lab.py group --group baselines
.venv\Scripts\python.exe compression_lab.py group --group pruning
.venv\Scripts\python.exe compression_lab.py group --group kd
.venv\Scripts\python.exe compression_lab.py select-kd
.venv\Scripts\python.exe compression_lab.py group --group hybrids
.venv\Scripts\python.exe compression_lab.py repeat-selected
```

To launch all 34 initial configurations in order:

```cmd
.venv\Scripts\python.exe compression_lab.py group --group all
```

Selected-seed repeats are a separate phase. Individual configurations can also be run directly:

```cmd
.venv\Scripts\python.exe compression_lab.py run --id oneshot_90
.venv\Scripts\python.exe compression_lab.py run --id oneshot_90 --seed 22
```

Missing training dependencies are run automatically. Interrupted training resumes from the last completed epoch with optimizer momentum restored and the epoch's data/augmentation seed reproduced. Completed runs are reused. The best validation top-1 checkpoint is selected; for iterative pruning, only checkpoints with the final pruning mask are eligible.

Use a new output directory when changing an experiment configuration. Avoid concurrent notebook and command-line writes to the same experiment directory.

## Benchmark and evaluate

Use a fresh process or kernel on an otherwise idle GPU. Benchmarking uses exported models, device-resident synthetic inputs, disabled gradients, FP32, and eager execution. Batch sizes 1 and 128 are measured separately; data loading and host-to-device transfer are excluded from inference latency. Timing uses 50 warm-up iterations, 200 measurements, and three repeated timing runs.

```cmd
.venv\Scripts\python.exe compression_lab.py benchmark-all
.venv\Scripts\python.exe compression_lab.py analyze
.venv\Scripts\python.exe compression_lab.py probabilities
.venv\Scripts\python.exe compression_lab.py freeze
.venv\Scripts\python.exe compression_lab.py test
.venv\Scripts\python.exe compression_lab.py analyze
```

The analysis records total and nonzero parameters, dense convolution/linear MACs, serialized FP32 state-dictionary bytes, median latency, run-level p95 latency, throughput, and baseline/peak allocated memory. Training time and peak training memory are recorded separately. Pruned zeros remain dense unless a separate sparse representation is explicitly introduced.

Deployment choices use seed-11 validation results:

1. Highest accuracy subject to both half the teacher's dense MACs and half its serialized size.
2. Lowest batch-1 latency within two percentage points of teacher accuracy.

`selection.json` freezes the choices and checkpoint hashes before final test access. Required repeated configurations must include all three seeds. Infeasible compression constraints are reported with a nearby alternative; test results are not used to retune configurations.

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

Regeneration replaces the notebook cells and clears saved outputs; retain a separate executed copy if those outputs are needed.

## References

- Hinton, Vinyals, and Dean. [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531), 2015.
- Han et al. [Learning both Weights and Connections for Efficient Neural Networks](https://arxiv.org/abs/1506.02626), 2015.
- Li et al. [Pruning Filters for Efficient ConvNets](https://arxiv.org/abs/1608.08710), 2017.
- Fang et al. [DepGraph: Towards Any Structural Pruning](https://arxiv.org/abs/2301.12900), 2023.
- PyTorch: [Pruning tutorial](https://pytorch.org/tutorials/intermediate/pruning_tutorial.html) and [KLDivLoss documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html).
