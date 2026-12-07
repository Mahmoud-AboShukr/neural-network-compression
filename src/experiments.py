"""Experiment registry, explicit prerequisites, and task orchestration."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
import torch
from .data import Data
from .models import CIFARResNet
from .checkpoints import load_model, model_payload, export_copy, cpu_state
from .pruning import prune_to, prune_channels, layer_sparsity
from .training import evaluate, fit
from .results import collect_results
from .utils import seed_all, write_json, torch_save, file_hash


def experiment_specs(T=4., alpha=.5):
    specs = [dict(id="teacher", family="dense", arch="teacher"),
             dict(id="student_ce", family="dense", arch="student"),
             dict(id="teacher_control", family="control", arch="teacher", source="teacher")]
    for s in [.3, .5, .7, .9, .95]:
        specs.append(dict(id=f"oneshot_{int(s*100)}", family="oneshot", arch="teacher", source="teacher", sparsity=s))
    for s in [.7, .9, .95]:
        specs.append(dict(id=f"iterative_{int(s*100)}", family="iterative", arch="teacher", source="teacher", sparsity=s))
    for f in [.25, .5, .75]:
        specs.append(dict(id=f"structured_{int(f*100)}", family="structured", arch="teacher", source="teacher", fraction=f))
    for t in [1, 2, 4, 8]:
        for a in [.25, .5, .75]:
            specs.append(dict(id=f"kd_T{t}_a{a:g}", family="kd", arch="student", teacher="teacher", T=t, alpha=a))
    best_id = f"kd_T{T:g}_a{alpha:g}"
    for kind, parent in [("unstructured", "oneshot_70"), ("structured", "structured_50")]:
        specs.append(dict(id=f"hybrid_{kind}", family="hybrid", arch="teacher", initial_from=parent,
                          teacher="teacher", T=T, alpha=alpha))
    for history, parent in [("ce", "student_ce"), ("kd", best_id)]:
        for kind in ["unstructured", "structured", "control"]:
            spec = dict(id=f"student_{history}_{kind}", family="student_prune", arch="student", source=parent)
            if kind == "unstructured":
                spec["sparsity"] = .7
            elif kind == "structured":
                spec["fraction"] = .5
            specs.append(spec)
    assert len(specs) == 34
    return {s["id"]: s for s in specs}


def seed_dir(cfg, run_id):
    return cfg.root / f"seed{cfg.seed}" / run_id


def chosen_kd(cfg):
    path = cfg.root / "kd-selection.json"
    if not path.exists():
        raise RuntimeError("Run the KD sweep and select_kd first")
    return json.loads(path.read_text(encoding="utf-8"))


def current_specs(cfg):
    path = cfg.root / "kd-selection.json"
    return experiment_specs(**{k: v for k, v in chosen_kd(cfg).items() if k in {"T", "alpha"}}) if path.exists() else experiment_specs()


def prerequisite_ids(spec):
    return list(dict.fromkeys(x for x in [spec.get("source"), spec.get("initial_from"), spec.get("teacher")] if x))


def missing_prerequisites(spec, cfg):
    missing = []
    for dependency in prerequisite_ids(spec):
        directory = seed_dir(cfg, dependency)
        required = ["done.json", "best.pt"]
        if dependency == spec.get("initial_from"):
            required.append("initial.pt")
        if not all((directory / name).exists() for name in required):
            missing.append(dependency)
        elif (directory / "manifest.json").exists():
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("config") != asdict(cfg):
                missing.append(f"{dependency} (configuration differs; use the original config or a new output directory)")
    if (spec["family"] == "hybrid" or spec.get("source", "").startswith("kd_")) and not (cfg.root / "kd-selection.json").exists():
        missing.append("KD hyperparameter selection (run scripts/run_distillation.py --select)")
    return missing


def require_prerequisites(spec, cfg):
    missing = missing_prerequisites(spec, cfg)
    if missing:
        raise RuntimeError(f"Cannot start {spec['id']} for seed {cfg.seed}. Complete these prerequisites first: "
                           + ", ".join(missing) + ". No prerequisite training was started.")


def task_status(cfg):
    """Read progress without loading data, initializing models, or starting training."""
    rows = []
    for spec in current_specs(cfg).values():
        directory = seed_dir(cfg, spec["id"])
        missing = missing_prerequisites(spec, cfg)
        if (directory / "done.json").exists() and (directory / "best.pt").exists():
            status = "completed"
        elif missing:
            status = "blocked"
        elif (directory / "last.pt").exists():
            status = "resumable"
        elif (cfg.root / "selection.json").exists():
            status = "frozen"
        else:
            status = "ready"
        rows.append(dict(id=spec["id"], seed=cfg.seed, family=spec["family"], status=status,
                         missing=missing, directory=str(directory)))
    return rows


def run_experiment(run_id, cfg, data=None):
    specs = current_specs(cfg)
    if run_id not in specs:
        raise KeyError(f"Unknown experiment {run_id}")
    spec = specs[run_id]
    directory = seed_dir(cfg, run_id)
    if (cfg.root / "selection.json").exists() and not (directory / "done.json").exists():
        raise RuntimeError("Selection is frozen; start a new output directory for new experiments")
    manifest = dict(config=asdict(cfg), spec=spec)
    if (directory / "manifest.json").exists():
        old = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if old != manifest:
            raise RuntimeError("Configuration changed; use a different output directory")
    if (directory / "done.json").exists():
        if not (directory / "best.pt").exists():
            raise RuntimeError(f"Completed task {run_id} is missing best.pt; restore its checkpoint before proceeding")
        return json.loads((directory / "done.json").read_text(encoding="utf-8"))
    # Fail before downloading data or writing run state. Never train a hidden dependency.
    require_prerequisites(spec, cfg)
    write_json(directory / "manifest.json", manifest)
    data = Data(cfg) if data is None else data
    source = spec.get("source")
    initial_from = spec.get("initial_from")
    seed_all(cfg.seed)
    before_parameters = None
    if initial_from:
        model = load_model(seed_dir(cfg, initial_from) / "initial.pt")
    elif source:
        model = load_model(seed_dir(cfg, source) / "best.pt")
    else:
        model = CIFARResNet(spec["arch"])
    if "sparsity" in spec and spec["family"] != "iterative":
        prune_to(model, spec["sparsity"])
    if "fraction" in spec:
        before_parameters = sum(p.numel() for p in model.parameters())
        prune_channels(model, spec["fraction"])
        assert sum(p.numel() for p in model.parameters()) < before_parameters
        model.train()
        model(torch.randn(2, 3, 32, 32)).sum().backward()
        model.zero_grad(set_to_none=True)
        # Restore BN statistics after the forward/backward smoke check via rebuilding surgery.
        seed_all(cfg.seed)
        model = load_model(seed_dir(cfg, source) / "best.pt")
        prune_channels(model, spec["fraction"])
    if not (directory / "initial.pt").exists():
        torch_save(directory / "initial.pt", dict(**model_payload(model), spec=spec, config=asdict(cfg), split_id=data.split_id))
        immediate = evaluate(model.to(cfg.torch_device), data.loader(), cfg.torch_device)
        model.cpu()
        write_json(directory / "immediate.json", immediate)
    else:
        model = load_model(directory / "initial.pt")
    teacher = load_model(seed_dir(cfg, spec["teacher"]) / "best.pt") if spec.get("teacher") else None
    dense = spec["family"] in {"dense", "kd"}
    epochs = cfg.dense_epochs if dense else cfg.recovery_epochs
    recovered, training = fit(model, data, cfg, directory, spec, epochs,
                              .1 * cfg.batch_size / 128 if dense else .01,
                              teacher=teacher, iterative_target=spec.get("sparsity") if spec["family"] == "iterative" else None,
                              warmup=cfg.warmup_epochs if dense else 0)
    del teacher, model
    result = evaluate(recovered.to(cfg.torch_device), data.loader(), cfg.torch_device)
    recovered.cpu()
    write_json(directory / "layers.json", layer_sparsity(recovered))
    exported = export_copy(recovered)
    torch_save(directory / "export-state.pt", cpu_state(exported))
    metrics = dict(id=run_id, seed=cfg.seed, family=spec["family"], mode=cfg.mode,
                   val_top1=result["top1"], val_top5=result["top5"], val_loss=result["loss"],
                   checkpoint=str(directory / "best.pt"), checkpoint_sha256=file_hash(directory / "best.pt"),
                   config_id=hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
                   split_id=data.split_id, **training)
    write_json(directory / "done.json", metrics)
    collect_results(cfg)
    return metrics


def select_kd(cfg):
    if cfg.seed != 11:
        raise ValueError("Select KD using initial seed 11 only")
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in (cfg.root / "seed11").glob("kd_*/done.json")]
    if len(rows) != 12:
        raise RuntimeError(f"Need all 12 KD configurations, found {len(rows)}")
    best = sorted(rows, key=lambda x: (-x["val_top1"], x["id"]))[0]
    spec = experiment_specs()[best["id"]]
    selection = dict(id=spec["id"], T=spec["T"], alpha=spec["alpha"], seed=11,
                     rule="highest validation top1; ties by lexicographic run id")
    path = cfg.root / "kd-selection.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != selection:
        raise RuntimeError("KD selection already frozen; use new output directory")
    write_json(path, selection)
    return selection


def run_group(group, cfg):
    if group == "all":
        run_group("baselines", cfg)
        run_group("pruning", cfg)
        run_group("kd", cfg)
        select_kd(cfg)
        return run_group("hybrids", cfg)
    families = {"baselines": {"dense", "control"}, "pruning": {"oneshot", "iterative", "structured"},
                "kd": {"kd"}, "hybrids": {"hybrid", "student_prune"}}
    data = None
    for spec in current_specs(cfg).values():
        if spec["family"] in families[group]:
            # A group explicitly requests all its tasks; prerequisites outside it must exist.
            if not (seed_dir(cfg, spec["id"]) / "done.json").exists():
                require_prerequisites(spec, cfg)
                if data is None:
                    data = Data(cfg)
            run_experiment(spec["id"], cfg, data)


def selected_repeat_ids(cfg):
    best = chosen_kd(cfg)["id"]
    # Include full student-history controls as well as the required teacher recovery controls.
    ids = ["teacher", "student_ce", "teacher_control", best, "oneshot_90", "iterative_90",
           "structured_50", "oneshot_70", "hybrid_unstructured", "hybrid_structured"]
    ids += [f"student_{h}_{k}" for h in ["ce", "kd"] for k in ["unstructured", "structured", "control"]]
    return ids


def repeat_selected(cfg, seeds=(11, 22, 33)):
    ids = selected_repeat_ids(cfg)
    for seed in seeds:
        local = replace(cfg, seed=seed)
        data = None
        for run_id in ids:
            if not (seed_dir(local, run_id) / "done.json").exists():
                require_prerequisites(current_specs(local)[run_id], local)
                if data is None:
                    data = Data(local)
            run_experiment(run_id, local, data)
