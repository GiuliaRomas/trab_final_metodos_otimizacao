from __future__ import annotations

import json
import logging
import random
import time
import uuid
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.optim import AdamW

from configs import config
from models.convnext_swin import create_model
from utils.early_stopping import EarlyStopping
from utils.evaluate import evaluate_model
from utils.train import calculate_class_weights, train_model

from utils.dataset import NascentesDataset, samples_to_dataframe
from utils.spatial_kfold import load_spatial_groups, create_spatial_folds
from utils.feature_cache import cache_frozen_backbone_features

from torch.utils.data import DataLoader, Subset

SEARCH_SPACE = config.ARCHITECTURE_SEARCH_SPACE

class _QuietLogger:
    def info(self, message):
        pass

# Calcula o número de elementos dos tensores para estimar operações elementares.

def _tensor_numel(value):
    shape = value.type().sizes()
    return math.prod(shape) if shape and all(d is not None for d in shape) else 0

def _flop_softmax(inputs, outputs):
    return {"softmax": 5 * _tensor_numel(outputs[0])}

def _flop_tanh(inputs, outputs):
    return {"tanh": 5 * _tensor_numel(outputs[0])}

def _flop_gelu(inputs, outputs):
    return {"gelu": 8 * _tensor_numel(outputs[0])}

def _flop_mul(inputs, outputs):
    return {"mul": _tensor_numel(outputs[0])}

def _flop_add(inputs, outputs):
    return {"add": _tensor_numel(outputs[0])}

def _flop_sum(inputs, outputs):
    return {"sum": max(0, _tensor_numel(inputs[0]) - _tensor_numel(outputs[0]))}

def _flop_div(inputs, outputs):
    return {"div": _tensor_numel(outputs[0])}

def _flop_sub(inputs, outputs):
    return {"sub": _tensor_numel(outputs[0])}

def _flop_pow(inputs, outputs):
    return {"pow": _tensor_numel(outputs[0])}


# Gera configurações candidatas a partir do espaço de busca definido no projeto.

def sample_configuration(rng: random.Random | None = None) -> dict:
    rng = rng or random
    branch_mode = rng.choice(SEARCH_SPACE["branch_mode"])

    return {"branch_mode": branch_mode,
            "hidden_dim": rng.choice(SEARCH_SPACE["hidden_dim"]),
            "attention_dim": rng.choice(SEARCH_SPACE["attention_dim"]),
            "dropout": rng.uniform(*SEARCH_SPACE["dropout"]),
            "activation": rng.choice(SEARCH_SPACE["activation"]),
            "fusion": rng.choice(SEARCH_SPACE["fusion"]) if branch_mode == "hybrid" else "none",
            "classifier_depth": rng.choice(SEARCH_SPACE["classifier_depth"])}


def normalize_configuration(configuration):
    """Padroniza a fusão inativa para indivíduos com apenas um ramo."""
    normalized = dict(configuration)
    normalized.setdefault("branch_mode", "hybrid")

    if normalized["branch_mode"] not in SEARCH_SPACE["branch_mode"]:
        raise ValueError(f"branch_mode inválido: {normalized['branch_mode']}")
    
    if normalized["branch_mode"] != "hybrid":
        normalized["fusion"] = "none"
    elif normalized.get("fusion") not in SEARCH_SPACE["fusion"]:
        normalized["fusion"] = SEARCH_SPACE["fusion"][0]
    
    return normalized


def get_search_logger(method, search_seed, reset=False):
    """Inicia um novo registro ou acrescenta ao existente ao retomar uma busca."""
    log_dir = config.LOGS_DIR / method
    log_dir.mkdir(parents=True, exist_ok=True)
    name = f"architecture_search.{method}.seed_{search_seed}"

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    
    if reset:
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()
    
    if not logger.handlers:
        handler = logging.FileHandler(log_dir / f"seed_{search_seed}.log", mode="w" if reset else "a", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(handler)
    
    return logger


def prepare_spatial_folds(fold_numbers=None):
    """Carrega os folds e armazena em cache os mapas fixos do backbone, sem augmentation; os dados de teste são excluídos."""
    
    classes = dict(zip(config.CLASS_NAMES, range(config.NUM_CLASSES)))
    image_dataset = NascentesDataset(config.TRAIN_DIR, classes, config.IMAGE_SIZE, config.MEAN, config.STD, augmentation=False)
    
    samples = samples_to_dataframe(image_dataset)
    
    groups = load_spatial_groups(config.PROJECT_DIR / "data" / "amostras" / "amostra_final.shp", samples.fid.tolist())
    _, folds = create_spatial_folds(samples, groups, n_splits=5, random_state=config.SEED)
    
    requested = config.OPTIMIZATION_FOLDS if fold_numbers is None else fold_numbers
    
    selected = [f for f in folds if f["fold"] in requested]
    
    if {f["fold"] for f in selected} != set(requested):
        raise ValueError(f"Fold inválido em OPTIMIZATION_FOLDS: {requested}")
    
    print(f"Pré-calculando features congeladas sem augmentation ({len(image_dataset)} imagens)")
    
    feature_model = create_model(num_classes=config.NUM_CLASSES, pretrained=config.PRETRAINED, freeze_backbone=config.FREEZE_BACKBONE).to(config.DEVICE)
    cached_dataset = cache_frozen_backbone_features(image_dataset, feature_model, config.BATCH_SIZE, config.DEVICE, config.NUM_WORKERS)
    
    del feature_model
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return cached_dataset, cached_dataset, selected


def prepare_spatial_fold(fold_number=1):
    """Função auxiliar compatível com chamadas antigas que precisam de um fold espacial."""
    train_dataset, val_dataset, folds = prepare_spatial_folds([fold_number])
    selected = folds[0]
    
    return train_dataset, val_dataset, selected["train_idx"], selected["val_idx"], selected["fold"]


def count_model_flops(model: nn.Module, device=None, input_size=(1, 3, 128, 128)) -> dict:
    """Conta os FLOPs do modelo completo com o grafo PyTorch rastreado pelo fvcore, incluindo operações funcionais."""
    try:
        from fvcore.nn import FlopCountAnalysis
    except ImportError as exc:
        raise RuntimeError("Instale fvcore (pip install fvcore) para contar FLOPs.") from exc
    
    device = device or next(model.parameters()).device
    was_training = model.training
    
    model.eval()
    
    sample = torch.zeros(input_size, device=device)
    analysis = (FlopCountAnalysis(model, sample)
                .unsupported_ops_warnings(False)
                .uncalled_modules_warnings(False))
    
    # O fvcore contabiliza convoluções, camadas lineares e multiplicações de atenção. 
    # foram adicionadas operações elemento a elemento,
    # reduções e ativações ausentes da configuração padrão que aparecem no Swin e no pooling.
    analysis.set_op_handle(
        "aten::softmax", _flop_softmax,
        "aten::tanh", _flop_tanh,
        "aten::gelu", _flop_gelu,
        "aten::mul", _flop_mul,
        "aten::add", _flop_add,
        "aten::add_", _flop_add,
        "aten::sum", _flop_sum,
        "aten::div", _flop_div,
        "aten::sub", _flop_sub,
        "aten::rsub", _flop_sub,
        "aten::pow", _flop_pow,
    )
    
    try:
        total = int(analysis.total())
        unsupported = analysis.unsupported_ops()
        uncalled = sorted(analysis.uncalled_modules())
    finally:
        model.train(was_training)

    # A criação de padding e máscaras e as comparações booleanas permanecem nos metadados, mas
    # não geram FLOPs aritméticos. Módulos não acionados também são mantidos para auditoria.
    return {"flops": total, "unsupported_ops": dict(unsupported), "uncalled_modules": uncalled}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

def evaluate_configuration(configuration, train_dataset, val_dataset, folds, method, evaluation, results_dir=None, seed_base=None):
    """Treina e valida em cada fold espacial configurado."""

    configuration = normalize_configuration(configuration)
    run_id = str(uuid.uuid4())
    
    seed_base = config.SEED if seed_base is None else int(seed_base)
    seed = seed_base
    
    logger = get_search_logger(method, seed_base)
    logger.info("Evaluation %s started; seed=%s config=%s", evaluation, seed, configuration)
    
    device = config.DEVICE
    
    fold_scores, fold_seeds = {}, {}
    total_training_seconds = 0.0
    
    flop_info = None
    params = None
    
    for fold_info in folds:
        fold = int(fold_info["fold"])
        fold_seed = seed_base + fold - 1
        fold_seeds[str(fold)] = fold_seed

        logger.info("Evaluation %s fold %s/%s started; training_seed=%s", evaluation, fold, len(folds), fold_seed)
        random.seed(fold_seed); np.random.seed(fold_seed); torch.manual_seed(fold_seed)
        
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(fold_seed)
        
        train_subset = Subset(train_dataset, fold_info["train_idx"])
        val_subset = Subset(val_dataset, fold_info["val_idx"])
        
        train_loader = DataLoader(train_subset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS, pin_memory=torch.cuda.is_available())
        val_loader = DataLoader(val_subset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=torch.cuda.is_available())
        
        # Os mapas do backbone já estão em cache, então cada modelo candidato precisa apenas da cabeça treinável.
        model = create_model(num_classes=config.NUM_CLASSES, pretrained=False, freeze_backbone=config.FREEZE_BACKBONE, **configuration).to(device)
       
        if flop_info is None:
            flop_info = count_model_flops(model, device, (1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE))
            params = count_parameters(model)
        
        weights, _ = calculate_class_weights(train_subset, config.NUM_CLASSES)
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))
        optimizer = AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=1e-4, weight_decay=5e-2)
        
        checkpoint_dir = (config.CHECKPOINT_DIR / "architecture_optimization" / method / f"seed_{seed_base}")
        checkpoint = checkpoint_dir / f"{run_id}_fold_{fold}.pth"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        
        stopper = EarlyStopping(config.EARLY_STOPPING_PATIENCE, config.EARLY_STOPPING_MIN_DELTA, mode="min", save_path=checkpoint)
        
        start = time.perf_counter()
        
        train_model(model, train_loader, val_loader, criterion, optimizer, stopper, device, config.NUM_EPOCHS, config.CLASS_NAMES, _QuietLogger(), config.FREEZE_BACKBONE)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        total_training_seconds += time.perf_counter() - start

        if checkpoint.exists():
            model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
            checkpoint.unlink()

        metrics, *_ = evaluate_model(model, val_loader, device, config.CLASS_NAMES)
        
        fold_scores[str(fold)] = metrics["f1_macro"]
        
        logger.info("Evaluation %s fold %s complete; val_f1_macro=%.6f elapsed_seconds=%.2f", evaluation, fold, metrics["f1_macro"], total_training_seconds)
        
        del model, optimizer, criterion, train_loader, val_loader
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    mean_f1 = float(np.mean(list(fold_scores.values())))
    
    row = {"method": method, "evaluation": evaluation, "run_id": run_id,
           "configuration": json.dumps(configuration, sort_keys=True), "f1_macro": mean_f1,
           "f1_macro_std": float(np.std(list(fold_scores.values()), ddof=1)) if len(fold_scores) > 1 else float("nan"),
           "fold_f1_scores": json.dumps(fold_scores, sort_keys=True),
           "fold_training_seeds": json.dumps(fold_seeds, sort_keys=True),
           "flops": flop_info["flops"], "parameters": params,
           "training_seconds": total_training_seconds,
           "status": "complete", "seed": seed, "search_seed": seed_base,
           "fold": ",".join(fold_scores),
           "unsupported_flop_ops": json.dumps(
               {"operators": flop_info["unsupported_ops"],
                "uncalled_modules": flop_info["uncalled_modules"]}, sort_keys=True)}
    
    logger.info("Evaluation %s complete; mean_val_f1_macro=%.6f flops=%s parameters=%s training_seconds=%.2f",
                evaluation, mean_f1, flop_info["flops"], params, total_training_seconds)
    
    return row


def append_result(row, results_dir):
    path = Path(results_dir) / f"{row['method']}_evaluations.csv"
    path.parent.mkdir(parents=True, exist_ok=True)

    columns = ["method", "evaluation", "generation", "run_id", "configuration", "f1_macro", "f1_macro_std",
               "fold_f1_scores", "fold_training_seeds", "flops", "parameters", "training_seconds",
               "status", "seed", "search_seed", "fold", "unsupported_flop_ops"]
    
    pd.DataFrame([{key: row.get(key) for key in columns}], columns=columns).to_csv(path, mode="a", header=not path.exists(), index=False)
    return path


def failure_result(method, evaluation, search_seed, fold, configuration, exc, generation=None):
    return {"method": method, "evaluation": evaluation,
            "generation": generation,
            "run_id": f"failed-{search_seed}-{evaluation}",
            "configuration": json.dumps(configuration, sort_keys=True),
            "status": f"failed: {type(exc).__name__}: {exc}",
            "seed": int(search_seed),
            "search_seed": int(search_seed),
            "fold": ",".join(str(item["fold"]) for item in fold) if isinstance(fold, list) else fold}


def save_search_artifacts(frame, method, results_dir):
    output = Path(results_dir); output.mkdir(parents=True, exist_ok=True)
    front = pareto_front(frame)
    front.to_csv(output / f"{method}_pareto.csv", index=False)

    complete = frame[frame.status == "complete"].copy()
    
    if complete.empty: 
        return front
    
    complete = complete.sort_values("evaluation")
    
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(complete.flops / 1e9, complete.f1_macro, alpha=0.6, label="Avaliações")
    
    if not front.empty: 
        ax.plot(front.flops / 1e9, front.f1_macro, "o-", label="Pareto")

    ax.set(xlabel="FLOPs (G)", ylabel="F1 macro validação", title=f"{method}: F1 vs FLOPs")
    ax.legend(frameon=False)
    _remove_top_right_spines(ax)

    fig.tight_layout()
    fig.savefig(output / f"{method}_pareto.png", dpi=160)
    plt.close(fig)

    complete["best_f1_so_far"] = complete.f1_macro.cummax()
    complete["best_flops_so_far"] = complete.flops.cummin()
    complete["pareto_count_so_far"] = [len(pareto_front(complete.iloc[:i+1])) for i in range(len(complete))]

    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    axes[0].plot(complete.evaluation, complete.best_f1_so_far)
    axes[0].set_ylabel("Melhor F1")
    axes[1].plot(complete.evaluation, complete.best_flops_so_far / 1e9)
    axes[1].set_ylabel("Menor FLOPs (G)")
    axes[2].plot(complete.evaluation, complete.pareto_count_so_far)
    axes[2].set_ylabel("Soluções Pareto")
    axes[2].set_xlabel("Avaliações")

    for axis in axes:
        _remove_top_right_spines(axis)

    fig.suptitle(method)
    fig.tight_layout()
    fig.savefig(output / f"{method}_evolution.png", dpi=160)
    plt.close(fig)
    
    return front

def _remove_top_right_spines(axis):
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)

def pareto_front(frame: pd.DataFrame) -> pd.DataFrame:
    valid = frame[(frame.status == "complete") & frame.f1_macro.notna() & frame.flops.notna()].copy()
    keep = []
    values = valid[["f1_macro", "flops"]].to_numpy()

    for i, (score, cost) in enumerate(values):
        dominated = np.any((values[:, 0] >= score) & (values[:, 1] <= cost) & ((values[:, 0] > score) | (values[:, 1] < cost)))
        keep.append(not dominated)

    return valid.loc[keep].sort_values("flops")


def summarize_seed_results(method, seed_result_dirs, results_dir):
    """Resume as seleções de Pareto por seed e escolhe o maior F1 de validação no conjunto."""
    output = Path(results_dir)
    output.mkdir(parents=True, exist_ok=True)
    all_rows, selected_rows = [], []
    
    for seed, folder in seed_result_dirs:
        path = Path(folder) / f"{method}_evaluations.csv"

        if not path.exists():
            continue
        
        frame = pd.read_csv(path)
        
        if frame.empty:
            continue
        
        frame["search_seed"] = seed
        
        all_rows.append(frame)
        front = pareto_front(frame)
        front.to_csv(Path(folder) / f"{method}_pareto.csv", index=False)
        
        if not front.empty:
            selected = front.sort_values(["f1_macro", "flops"], ascending=[False, True]).iloc[0].to_dict()
            selected["search_seed"] = seed
            selected_rows.append(selected)

    if not all_rows:
        return pd.DataFrame(), pd.DataFrame()
    
    combined = pd.concat(all_rows, ignore_index=True)
    combined.to_csv(output / f"{method}_all_seeds_evaluations.csv", index=False)

    combined_front = pareto_front(combined)
    combined_front.to_csv(output / f"{method}_all_seeds_pareto.csv", index=False)

    selected_frame = pd.DataFrame(selected_rows)
    selected_frame.to_csv(output / f"{method}_selected_per_seed.csv", index=False)

    if not selected_frame.empty:
        selected_final = selected_frame.sort_values(["f1_macro", "flops"], ascending=[False, True]).head(1)
        selected_final.to_csv(output / f"{method}_selected_by_f1.csv", index=False)

        metrics = [name for name in ("f1_macro", "f1_macro_std", "flops", "parameters", "training_seconds") if name in selected_frame]
        
        summary = pd.DataFrame({"mean": selected_frame[metrics].mean(), "std": selected_frame[metrics].std(ddof=1)})
        summary.to_csv(output / f"{method}_seed_summary.csv", index_label="metric")
    
    save_search_artifacts(combined, f"{method}_all_seeds", output)
    return selected_frame, combined_front

def suggest_configuration(trial):
    branch_mode = trial.suggest_categorical("branch_mode", SEARCH_SPACE["branch_mode"])

    return {"branch_mode": branch_mode,
            "hidden_dim": trial.suggest_categorical("hidden_dim", SEARCH_SPACE["hidden_dim"]),
            "attention_dim": trial.suggest_categorical("attention_dim", SEARCH_SPACE["attention_dim"]),
            "dropout": trial.suggest_float("dropout", *SEARCH_SPACE["dropout"]),
            "activation": trial.suggest_categorical("activation", SEARCH_SPACE["activation"]),
            "fusion": (trial.suggest_categorical("fusion", SEARCH_SPACE["fusion"])
                       if branch_mode == "hybrid" else "none"),
            "classifier_depth": trial.suggest_categorical("classifier_depth", SEARCH_SPACE["classifier_depth"])}


def nondominated_sort(population):
    """Ordenação rápida por não dominância do NSGA-II; os objetivos são maximizar o F1 e minimizar os FLOPs."""
    fronts, dominates, dominated_count = [], [[] for _ in population], [0] * len(population)

    for i, a in enumerate(population):
        for j, b in enumerate(population):
            if i == j: 
                continue

            a_better = a["f1_macro"] >= b["f1_macro"] and a["flops"] <= b["flops"]
            b_better = b["f1_macro"] >= a["f1_macro"] and b["flops"] <= a["flops"]
            a_strict = a["f1_macro"] > b["f1_macro"] or a["flops"] < b["flops"]
            b_strict = b["f1_macro"] > a["f1_macro"] or b["flops"] < a["flops"]
            
            if a_better and a_strict: 
                dominates[i].append(j)
            elif b_better and b_strict: 
                dominated_count[i] += 1

    current = [i for i, n in enumerate(dominated_count) if n == 0]

    while current:
        fronts.append(current); following = []
        for i in current:
            for j in dominates[i]:
                dominated_count[j] -= 1
                if dominated_count[j] == 0: following.append(j)
        current = following

    return fronts


def crowding_distance(front, population):
    distances = {i: 0.0 for i in front}

    if len(front) <= 2:
        return {i: float("inf") for i in front}
    
    for key, reverse in (("f1_macro", True), ("flops", False)):
        objective_values = {index: population[index][key] for index in front}
        order = sorted(front, key=objective_values.__getitem__, reverse=reverse)
        distances[order[0]] = distances[order[-1]] = float("inf")
        low, high = population[order[-1]][key], population[order[0]][key]
        
        if high == low: 
            continue

        for k in range(1, len(order)-1):
            distances[order[k]] += (population[order[k-1]][key] - population[order[k+1]][key]) / (high-low)

    return distances


def genetic_child(parent_a, parent_b, rng=None, mutation_rate=0.05, crossover_rate=1.00):
    rng = rng or random

    if rng.random() < crossover_rate:
        child = {key: (parent_a[key] if rng.random() < 0.5 else parent_b[key]) for key in SEARCH_SPACE}
    else:
        parent = parent_a if rng.random() < 0.5 else parent_b
        child = dict(parent)

    if rng.random() < mutation_rate: 
        child["hidden_dim"] = rng.choice(SEARCH_SPACE["hidden_dim"])

    if rng.random() < mutation_rate: 
        child["attention_dim"] = rng.choice(SEARCH_SPACE["attention_dim"])

    if rng.random() < mutation_rate: 
        child["dropout"] = rng.uniform(*SEARCH_SPACE["dropout"])

    for key in ("branch_mode", "activation", "classifier_depth"):
        if rng.random() < mutation_rate: 
            child[key] = rng.choice(SEARCH_SPACE[key])

    if child["branch_mode"] == "hybrid":
        if child["fusion"] not in SEARCH_SPACE["fusion"] or rng.random() < mutation_rate:
            child["fusion"] = rng.choice(SEARCH_SPACE["fusion"])
            
    return normalize_configuration(child)
