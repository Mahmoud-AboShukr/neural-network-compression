"""Generate the explanation/analysis notebook, importing the shared src modules."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
cells = []


def md(text):
    cells.append(dict(cell_type="markdown", metadata={}, source=text.strip() + "\n"))


def code(text):
    cells.append(dict(cell_type="code", metadata={}, source=text.strip() + "\n", execution_count=None, outputs=[]))


md(r"""
# Neural network compression: a complete experimental workflow

**CIFAR-100 | ResNet-34 teacher | narrow ResNet-18 student | PyTorch**

This notebook explains the compression methods, imports the reusable implementation from `src/`,
and inspects saved experiment results. Train individual tasks using the commands in `scripts/`.
The legacy `compression_lab.py` entry point remains available for compatibility.

**Scientific question:** which method preserves accuracy while actually reducing deployment cost?
Zeros, physical tensor dimensions, file size and measured runtime are different quantities.

The original PDF is the experimental specification. Results are produced by actual experiment runs;
no accuracy or speedup has been invented. Stage-output/dependency-graph and feature-distillation
extensions are outside the current implementation.

## How to use this notebook

1. Open this notebook from the repository root using the project virtual environment.
2. Run all cells with the switches below unchanged to import the modules and perform numerical checks.
3. Complete the task commands in `README.md` one at a time. Each task saves its own checkpoints.
4. Inspect progress with `python scripts/status.py`. A missing prerequisite stops the requested task.
5. Benchmark saved models from a fresh terminal process, then enable `RUN_ANALYSIS` here.
6. Freeze validation choices and run final test evaluation through `scripts/evaluate_models.py`.

The laptop detected during preparation has an RTX 3050 Ti with 4 GB of GPU memory. Full training uses
batch 64 instead of the suggested 128, with dense initial LR 0.05 (linear batch scaling). Report
this deviation and its effect on BatchNorm. Recovery LR stays 0.01. No AMP or gradient accumulation
is used in core experiments. A larger GPU may be needed for some measurements; OOM is recorded
as missing, never replaced by a timing at a different batch size.
""")
code(r"""
from pathlib import Path
import os

ROOT = Path.cwd()
assert (ROOT / 'src').is_dir(), 'Start Jupyter in the project repository folder.'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

SMOKE = False
RUN_ANALYSIS = False

print('Project folder:', ROOT)
print('Mode:', 'synthetic smoke checks' if SMOKE else 'full CIFAR-100 experiments')
""")

sections = {
    "Imports and reproducibility": "import copy\nimport gc\nimport json\nimport math\nimport numpy as np\nimport torch\nfrom torch import nn\nfrom torch.nn import functional as F\nfrom src.config import Config\nfrom src.utils import seed_all, environment",
    "CIFAR-100: fixed stratified split and training-only normalization": "from src.data import Data",
    "CIFAR ResNets: explicit BasicBlocks and residual projection shortcuts": "from src.models import BasicBlock, CIFARResNet\nfrom src.checkpoints import load_model, export_copy",
    "Unstructured pruning: exact cumulative budgets and immutable masks": "from src.pruning import prune_to, mask_snapshot, check_masks, layer_sparsity",
    "Structured pruning: physical surgery and equivalence to activation masking": "from src.pruning import prune_channels",
    "Knowledge distillation and evaluation": "from src.distillation import kd_loss\nfrom src.training import evaluate",
    "Training: epoch-level resume, best validation checkpoints, and fixed masks": "from src.training import fit, lr_for_epoch, optimizer_parameters",
    "Experiment registry: the 34-run initial matrix and dependency management": "from src.experiments import experiment_specs, task_status, chosen_kd",
    "Controlled FP32 benchmarking: dense MACs, serialization, latency and memory": "from src.benchmarking import count_macs",
    "Selection freeze, final test evaluation, uncertainty and Pareto analysis": "from src.analysis import analyze, probability_examples\nfrom src.selection import pareto_mask",
}


def section(title):
    code(sections[title])


md(r"""
## 1. Reproducibility and environment

Keep the stratified split seed at **42** and use training seeds **11, 22, 33**. A fixed seed reduces
variation but does not guarantee bitwise agreement across different GPUs or library versions.
We disable TF32, use FP32 eager execution and request deterministic algorithms with warnings for
unsupported operations. Save exact package versions, driver, CUDA, hardware and configuration.

Checkpoint writes are atomic. Training resumes from the end of the last completed epoch, including
optimizer momentum. Data order and augmentation RNG are reseeded per epoch, so an interrupted
epoch is rerun from its beginning. Do not change batch size, epochs, or other configuration midway
through a run; use a new output directory for a changed study.
""")
section("Imports and reproducibility")
code("""
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image

cfg = Config(**json.loads((ROOT / ('configs/smoke.json' if SMOKE else 'configs/full.json')).read_text()))
torch.set_num_threads(min(4, os.cpu_count() or 1))
seed_all(cfg.seed)
display(environment(cfg))
""")
md(r"""
## 2. Dataset and leakage prevention

CIFAR-100 contains 500 training images per class. For each class, randomly allocate **450 to training
and 50 to validation** using seed 42. This gives a 45,000/5,000 split; save its indices and hash.

Compute channel mean and standard deviation from the 45,000 training images only. Training uses
random 32×32 crops with padding 4 and horizontal flips; validation uses normalization only.
The 10,000-image test set is not instantiated until final selection has been frozen.

Synthetic smoke data only check execution. Their accuracy is meaningless and their files are
isolated under `smoke_runs/`. Data download is deferred until a training phase is requested.
""")
section("CIFAR-100: fixed stratified split and training-only normalization")
md(r"""
## 3. Dense teacher and student

The teacher has block counts **[3,4,6,3]** and widths **[64,128,256,512]**. The student has
**[2,2,2,2]** and widths **[32,64,128,256]**. Both use a 3×3 stride-1 stem, no initial max-pool,
global average pooling and a 100-class linear head. A projection shortcut changes spatial or
channel dimensions when necessary.

For a standard convolution, per-image MACs are

\[
H_{out}W_{out}C_{in}C_{out}k^2.
\]

Parameters scale with channel products, whereas MACs also depend on spatial resolution. Early
stages process large maps; later stages have more channels. Use the exported `mac-layers.json`
input/output shapes to explain which stages dominate in your measured architectures.
""")
section("CIFAR ResNets: explicit BasicBlocks and residual projection shortcuts")
md(r"""
## 4. Unstructured magnitude pruning

Eligible weights are convolution and linear kernels. Biases and normalization parameters are
excluded. Global pruning ranks all eligible weights by absolute value and zeros the smallest.
Report eligible sparsity separately from total parameter sparsity.

**One-shot:** start each target 30%, 50%, 70%, 90%, 95% from the same dense teacher checkpoint,
measure immediate damage, and recover for 40 epochs with fixed masks.

**Iterative:** for final target \(s_*\in\{0.70,0.90,0.95\}\), use five rounds:

\[
s_k=1-(1-s_*)^{k/5},\qquad
q_k=\frac{s_k-s_{k-1}}{1-s_{k-1}}.
\]

Here \(q_k\) is the fraction of surviving weights to remove. The implementation uses integer
counts to hit `round(s_k * N)` exactly, avoiding accumulated rounding drift. Each round has eight
recovery epochs, with one cosine schedule across all 40. Compare with an unpruned 40-epoch control.

Masks are checked after every optimizer step. The stored original weights may move under momentum
or weight decay, but the **effective weights** `weight_orig * weight_mask` must stay zero at removed
positions. Best-checkpoint selection for iterative pruning begins only after the final mask exists.
""")
section("Unstructured pruning: exact cumulative budgets and immutable masks")
md(r"""
## 5. Safe physical channel pruning

Score output channels of each block's first convolution by the sum of absolute kernel weights.
Remove 25%, 50%, or 75% **locally**, preserving at least one hidden channel. Slice `conv1` outputs,
BN affine parameters and running statistics, and `conv2` inputs. Leave `conv2` outputs and the
residual shortcut dimensions unchanged.

Each block is checked against an unmodified reference with discarded intermediate activations
zeroed **after BN and ReLU**. Masking only convolution weights is insufficient because BN can
produce nonzero output from a zero input. The optimizer is created after surgery.

Removing half of the intermediate channels does not halve every parameter: the stem, shortcut
projections, second BN layers and classifier remain. Stage-output pruning would additionally need
to coordinate residual additions, projection shortcuts, downstream inputs and the classifier.
""")
section("Structured pruning: physical surgery and equivalence to activation masking")
md(r"""
## 6. Knowledge distillation: derivation and implementation

Let \(p_t=\operatorname{softmax}(z_t/T)\) and \(p_s=\operatorname{softmax}(z_s/T)\). For one image:

\[
L_{soft}=T^2\sum_j p_{t,j}\log\frac{p_{t,j}}{p_{s,j}}.
\]

Because
\(\partial\log p_{s,j}/\partial z_{s,i}=(\delta_{ij}-p_{s,i})/T\),

\[
\frac{\partial L_{soft}}{\partial z_{s,i}}
=T(p_{s,i}-p_{t,i}).
\]

For `batchmean`, divide this expression by batch size \(B\); multiplying the KD term by
\(\alpha\) scales its gradient by \(\alpha\). The full objective also adds the CE gradient
weighted by \(1-\alpha\).

At large \(T\),
\(p_i\approx 1/C+(z_i-\bar z)/(CT)\), so the scaled gradient tends to
\([(z_{s,i}-\bar z_s)-(z_{t,i}-\bar z_t)]/C\). Without \(T^2\), the gradient would shrink
approximately as \(1/T^2\). Higher temperature exposes relative logit information, but excessive
softening and an inaccurate teacher can hurt learning.

Use the KL direction **teacher || student**, passing student log-probabilities and teacher
probabilities to PyTorch. The frozen teacher is in `eval()` and sees the **same augmented input**
as the student. Teacher inference runs without autograd. Ordinary inference uses \(T=1\).

The sweep uses \(T\in\{1,2,4,8\}\), \(\alpha\in\{0.25,0.5,0.75\}\), 200 epochs each.
Student initialization, data order and augmentation seeds match the supervised baseline.
""")
section("Knowledge distillation and evaluation")
md("""
## 7. Training, recovery and resumable experiment management

Dense/KD training: SGD, momentum 0.9, weight decay 0.0005, five-epoch warm-up and cosine decay.
Recovery: 40 epochs, initial LR 0.01 and cosine decay. No label smoothing or mixup.
Save `initial.pt`, `last.pt`, the highest-validation `best.pt`, histories and configurations.
Validation accuracy determines selection; test accuracy never determines a hyperparameter.

Training objectives differ between CE and KD, so the plotted KD training objective and validation
CE are explicitly labeled. Their numerical magnitudes should not be interpreted as the same loss.
Training cost includes the teacher forward pass, validation and inference-related allocations during
each training epoch; checkpoint disk writes are excluded. Report this convention.
""")
section("Training: epoch-level resume, best validation checkpoints, and fixed masks")
section("Experiment registry: the 34-run initial matrix and dependency management")
code("""
# Inspect the complete initial experiment matrix without launching training.
matrix = pd.DataFrame(experiment_specs().values()).fillna('')
display(matrix)
display(matrix.groupby('family').size().rename('runs'))
""")
md("""
## 8. Numerical checks before spending GPU time

These checks use random inputs, not CIFAR-100. They verify output dimensions, KD gradient scaling,
mask persistence, structured surgery equivalence and model reconstruction. The larger test suite
also exercises iterative recovery and checkpoint resume (`python -m unittest discover -s tests -v`).
""")
code("""
seed_all(11)
for arch in ['teacher', 'student']:
    check_model = CIFARResNet(arch).eval()
    with torch.no_grad():
        assert check_model(torch.randn(2, 3, 32, 32)).shape == (2, 100)
del check_model

s = torch.randn(4, 100, requires_grad=True)
t = torch.randn(4, 100, requires_grad=True)
y = torch.tensor([1, 2, 3, 4])
torch.testing.assert_close(kd_loss(s, t, y, 4, 0), F.cross_entropy(s, y))
assert abs(kd_loss(s, s, y, 4, 1).item()) < 1e-5
kd_loss(s, t, y, 4, 1).backward()
expected = 4 * (F.softmax(s.detach()/4, 1) - F.softmax(t.detach()/4, 1)) / len(y)
torch.testing.assert_close(s.grad, expected, rtol=1e-4, atol=1e-7)
assert t.grad is None
del s, t, y, expected

check_model = CIFARResNet('student')
prune_to(check_model, .7)
fixed = mask_snapshot(check_model)
optimizer = torch.optim.SGD(check_model.parameters(), lr=.01, momentum=.9, weight_decay=5e-4)
F.cross_entropy(check_model(torch.randn(2, 3, 32, 32)), torch.tensor([1,2])).backward()
optimizer.step()
check_masks(check_model, fixed)
del check_model, optimizer, fixed

check_model = CIFARResNet('student')
before = sum(p.numel() for p in check_model.parameters())
prune_channels(check_model, .5)  # checks every block against masked reference
assert sum(p.numel() for p in check_model.parameters()) < before
check_model(torch.randn(2, 3, 32, 32)).sum().backward()
del check_model
gc.collect()
print('Numerical checks passed. No dataset training results have been generated by these checks.')
""")
md("""
## 9. Execute dense baselines

Run the following tasks separately in a terminal. Data preparation downloads CIFAR-100.
Both models must learn substantially above 1% chance accuracy. Inspect curves, data and architecture
if they do not. Verify the teacher is actually better on validation; do not assume it.

Interrupted runs resume from `last.pt`; completed runs are reused. The teacher recovery control
uses the dense teacher checkpoint and an additional 40 CE epochs.
""")
code("""
print('Task 1: python scripts/prepare_data.py')
print('Task 2: python scripts/train_baselines.py --model teacher')
print('Task 3: python scripts/train_baselines.py --model student')
print('Control: python scripts/train_baselines.py --model teacher-control')
display(pd.DataFrame(task_status(cfg)))
""")
md("""
## 10. Execute pruning experiments

Run one target at a time; the complete grid has five one-shot, three iterative and three structured configurations. Each target
starts from the same selected teacher checkpoint. `immediate.json` records pre-recovery accuracy;
`history.json` records recovery. Per-layer sparsity and shapes are retained for analysis.
""")
code("""
print('One target: python scripts/run_pruning.py --method oneshot --amount 70')
print('Iterative:  python scripts/run_pruning.py --method iterative --amount 90')
print('Structured: python scripts/run_pruning.py --method structured --amount 50')
print('Repeat explicitly for other targets. The teacher checkpoint must already exist.')
""")
md("""
## 11. Execute KD sweep and freeze its hyperparameters

This is twelve separate full student training runs. Select the highest seed-11 validation top-1,
using the lexicographic run id to break exact ties. The selection is saved and reused unchanged
in hybrid experiments and repeated seeds. Each seed has its own trained teacher; within that seed,
all KD comparisons reuse exactly the same teacher checkpoint.
""")
code("""
print('One KD run: python scripts/run_distillation.py --temperature 4 --alpha 0.5')
print('After all 12 settings: python scripts/run_distillation.py --select')
""")
md("""
## 12. Hybrid experiments and controls

**KD-assisted teacher recovery:** recover the 70%-sparse teacher and the 50%-intermediate-channel
teacher using CE versus KD. KD runs reload the exact `initial.pt` used for the corresponding CE
recovery. Reuse the selected student KD hyperparameters without retuning.

**Prune a distilled student:** start from the best supervised and distilled students. For each,
run 70% eligible pruning, 50% intermediate-channel removal, and an unpruned 40-epoch CE control.

Use paired differences to compare KD versus CE at the same pruning budget. Also compare each
pruned student with its own extra-training control: raw differences between pruned CE and KD
students can retain the original accuracy gap and do not alone prove greater pruning tolerance.
""")
code("""
print('python scripts/run_hybrids.py --id hybrid_unstructured')
print('python scripts/run_hybrids.py --id hybrid_structured')
print('python scripts/run_hybrids.py --help  # list all eight task ids')
""")
md("""
## 13. Repeat selected configurations across three seeds

Repeat dense baselines, selected KD, 90% one-shot/iterative, 50% structured, hybrid recoveries and
their relevant CE controls using seeds 11, 22, 33. The implementation also repeats all student
history/pruning controls for a stronger comparison. Existing seed-11 runs are reused.

Report **mean and sample standard deviation** across training seeds. For matched comparisons,
calculate within-seed accuracy differences before taking their mean and SD. Three seeds provide
limited uncertainty information; individual test images are not independent training runs.
""")
code("""
print('Inspect the plan: python scripts/repeat_selected.py --seed 22 --list')
print('Run one seed: python scripts/repeat_selected.py --seed 22')
print('Or run individual task scripts with --seed 22, then repeat for --seed 33.')
""")
md(r"""
## 14. Benchmark exported models under one controlled protocol

Use the evaluation script from a fresh terminal process. Do not run other GPU workloads.
Benchmark model-only execution with synthetic GPU-resident inputs,
`eval()`, no gradients, FP32 and eager execution. Exclude loading and host-to-device transfers.

At batch sizes **1 and 128**, warm up 50 iterations, measure 200 timings, and repeat three times.
Report median of run medians and each run's p95. Measure throughput separately without
per-iteration synchronization. Record peak allocated memory **and baseline allocation**, including
the already allocated model and inputs. Only the measured model is moved to the GPU.

Count total parameters \(P\), actual nonzeros \(P_{nz}\), dense convolution/linear MACs and
FP32 state-dict bytes. Export removes pruning reparameterizations; it does not convert dense
zeros to sparse storage. Sparse index encoding and hardware sparse kernels are optional extensions.

\[
R_P=P_{teacher}/P,\quad R_{nz}=P_{teacher}/P_{nz},\quad
R_{size}=B_{teacher}/B,\quad S=L_{teacher}/L.
\]

Ratios use the same-seed teacher and fixed batch size. A smaller MAC count need not yield lower
latency: channel alignment, available kernels, launches and memory traffic affect GPU execution.
CPU timing is supported but must be labeled as CPU; it is not evidence of GPU speedup.
""")
section("Controlled FP32 benchmarking: dense MACs, serialization, latency and memory")
code("""
print('One model: python scripts/evaluate_models.py benchmark --id teacher')
print('All completed models: python scripts/evaluate_models.py benchmark --all')
""")
md(r"""
## 15. Selection, test isolation and analysis functions

The deployment rule is frozen in advance: use **seed-11 validation results** to select the
highest-accuracy model meeting both half-MAC and half-size constraints; separately select the
lowest batch-1 latency within two percentage points of the seed-11 teacher. Ties use run id.
Repeated seeds quantify uncertainty rather than changing the hyperparameter choice.

Before final test access, freeze the selected KD setting, deployment choices and SHA-256 hashes
of checkpoints. Missing half-cost feasibility is reported with the nearest relative-cost alternative.
The teacher itself makes the two-percentage-point accuracy constraint feasible if no compressed
model qualifies; report explicitly if it is the fastest qualifying model.

A configuration is Pareto dominated if another has at least as high accuracy and at most as much
cost, with one strict improvement. The plots use validation means and show across-seed sample SD;
the test table is generated separately after the frozen evaluation. A single run's SD stays missing.
""")
section("Selection freeze, final test evaluation, uncertainty and Pareto analysis")
code("""
if RUN_ANALYSIS:
    display(analyze(cfg))
    if (cfg.root / 'kd-selection.json').exists():
        probability_examples(cfg)
    for image_path in sorted((cfg.root / 'analysis').glob('*.png')):
        if image_path.name.startswith('learning-'):
            continue  # Learning curves remain available in the analysis folder.
        display(Image(filename=str(image_path)))
else:
    print('Analysis is disabled until runs are available.')
""")
code("""
print('Freeze choices: python scripts/evaluate_models.py freeze')
print('Final test: python scripts/evaluate_models.py test')
print('Refresh analysis: python scripts/evaluate_models.py analyze')
print('This notebook execution does not load or evaluate test data.')
""")
md(r"""
## 16. Scientific discussion: answer from your generated evidence

After the full study, support each answer with the named CSV/figure and actual numbers:

1. **Dense baselines:** how much validation/test accuracy changes with reduced depth and width;
   explain parameter/MAC ratios using `mac-layers.json`. Verify teacher quality and learning curves.
2. **Magnitude pruning:** compare immediate damage, recovery and per-layer sparsity. Small weight
   magnitude ignores activation scale, compensation across weights and nonlinear interactions.
   Layer sparsity alone does not establish sensitivity; immediate/recovery changes and optional
   controlled layer ablations provide stronger evidence.
3. **Iterative versus one-shot:** use 90% paired differences and the equal 40-epoch recovery budget.
   Compare both with `teacher_control`. Does a gradual schedule improve recovery consistently?
4. **Structured versus unstructured:** compare at similar validation accuracy and, where possible,
   nonzero counts. State explicitly if the tested grid contains no close match. Compare real dense
   MACs, file bytes and both batch latencies. Do not equate channel removal with global sparsity.
5. **KD:** interpret the heatmap, curves and all-100-class probability plots for three validation
   images including a teacher error. Do the softer targets carry useful class similarities? Compare
   training cost (including teacher forward) with unchanged student inference architecture.
6. **Hybrids:** compare `hybrid_unstructured - oneshot_70` and
   `hybrid_structured - structured_50` within seed. These isolate recovery loss at the same start.
7. **Student training history:** compare CE/KD pruning losses relative to each history's unpruned
   extra-training control. If KD starts higher but loses equally much on pruning, that is different
   from greater pruning tolerance. Note that selected KD settings were optimized for a different
   objective than teacher recovery and may not transfer optimally.
8. **Deployment:** justify the frozen choices and report test results without changing them.
   Discuss hardware specificity, three-seed uncertainty, negative results, memory limitations and
   the restricted structured search space.

No numerical conclusions are supplied before training. Incomplete runs and OOM measurements
must be disclosed; smoke outputs cannot be substituted for scientific results.

## 17. Deliverables and report structure

The generated project provides the notebook, shared source, configuration files, pinned direct
dependencies and setup/run commands. Full execution adds raw metrics, per-seed checkpoints,
environment locks, learning curves, paired comparisons, Pareto plots and deployment choices.

For the requested **6–8 page report**, allocate roughly:

| Topic | Pages | Main evidence |
|---|---:|---|
| Objective, data, architectures and reproducibility | 1 | Environment and split |
| Dense baselines and computation | 1 | Curves, shapes, baseline table |
| Unstructured and structured pruning | 1.5–2 | Recovery, layer sparsity, runtime |
| KD and hybrid controls | 1.5–2 | Heatmap, probabilities, paired differences |
| Deployment, Pareto trade-offs and limitations | 1–2 | Summary table, cost plots, test choices |

The report must be written around the actual results after execution. Keep selected checkpoints or
provide reproducible links, and include limitations and failures rather than hiding them.

## References

- Assignment: local `compression_lab.pdf`, Sections 1–10.
- [Hinton et al., Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531).
- [Han et al., Learning both Weights and Connections](https://arxiv.org/abs/1506.02626).
- [Li et al., Pruning Filters for Efficient ConvNets](https://arxiv.org/abs/1608.08710).
- [Fang et al., DepGraph](https://arxiv.org/abs/2301.12900).
- [PyTorch pruning tutorial](https://pytorch.org/tutorials/intermediate/pruning_tutorial.html).
- [PyTorch KLDivLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html).
- [Pinned PyTorch installation commands](https://pytorch.org/get-started/previous-versions/).
""")

notebook = dict(cells=cells, metadata=dict(
    kernelspec=dict(display_name="Python (TP compression)", language="python", name="python3"),
    language_info=dict(name="python", version="3.10.11")), nbformat=4, nbformat_minor=5)
for i, cell in enumerate(cells):
    cell["id"] = f"compression-{i:03d}"
(ROOT / "compression_lab.ipynb").write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"Wrote {len(cells)} cells to compression_lab.ipynb")
