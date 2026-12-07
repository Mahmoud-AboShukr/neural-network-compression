"""Compatibility imports and CLI. New task commands live in scripts/."""
from src.config import Config
from src.utils import seed_all, write_json, torch_save, file_hash, environment
from src.data import Data
from src.models import BasicBlock, CIFARResNet, eligible
from src.checkpoints import cpu_state, model_payload, restore_model, load_model, export_copy
from src.pruning import prune_to, mask_snapshot, check_masks, layer_sparsity, prune_channels
from src.distillation import kd_loss
from src.training import evaluate, lr_for_epoch, optimizer_parameters, fit
from src.results import collect_results
from src.experiments import experiment_specs, seed_dir, chosen_kd, current_specs, run_experiment, select_kd, run_group, repeat_selected
from src.benchmarking import count_macs, timed_inference, benchmark, benchmark_all
from src.selection import pareto_mask, freeze_selection, final_test
from src.analysis import analyze, probability_examples
from src.cli import main

if __name__ == "__main__":
    main()
