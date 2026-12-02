import json
import random
import pandas as pd

from configs import config
from utils.architecture_search import (
    SEARCH_SPACE,
    append_result,
    crowding_distance,
    evaluate_configuration,
    failure_result,
    get_search_logger,
    normalize_configuration,
    pareto_front,
    prepare_spatial_folds,
    sample_configuration,
    save_search_artifacts,
    summarize_seed_results,
)

METHOD = "local_search"
DROPOUT_STEP = 0.05
REFERENCE_CONFIGURATION = {
    "branch_mode": "hybrid",
    "hidden_dim": 512,
    "attention_dim": 128,
    "dropout": 0.4,
    "activation": "GELU",
    "fusion": "concat",
    "classifier_depth": 1,
}


def initial_configuration(initialization="reference", seed=None):
    """Retorna a configuração inicial de referência ou uma configuração aleatória reproduzível."""
    if initialization == "reference":
        return normalize_configuration(REFERENCE_CONFIGURATION)
    if initialization == "random":
        return normalize_configuration(sample_configuration(random.Random(seed)))
    raise ValueError("initialization deve ser 'reference' ou 'random'.")


def configuration_key(configuration):
    """Retorna uma chave estável para uma configuração de arquitetura normalizada."""
    normalized = normalize_configuration(configuration)
    return json.dumps(normalized, sort_keys=True)


def configuration_neighbors(configuration, dropout_step=DROPOUT_STEP):
    """Gera vizinhos de uma configuração, alterando um fator por vez."""
    current = normalize_configuration(configuration)
    neighbors = []

    for field in ("branch_mode", "activation", "classifier_depth"):
        for value in SEARCH_SPACE[field]:
            if value == current[field]:
                continue
            candidate = dict(current)
            candidate[field] = value
            if field == "branch_mode":
                candidate["fusion"] = current["fusion"] if value == "hybrid" else "none"
            neighbors.append(normalize_configuration(candidate))

    for field in ("hidden_dim", "attention_dim"):
        values = SEARCH_SPACE[field]
        position = values.index(current[field])
        for adjacent_position in (position - 1, position + 1):
            if 0 <= adjacent_position < len(values):
                candidate = dict(current)
                candidate[field] = values[adjacent_position]
                neighbors.append(normalize_configuration(candidate))

    dropout_low, dropout_high = SEARCH_SPACE["dropout"]
    for direction in (-1, 1):
        candidate = dict(current)
        candidate["dropout"] = round(min(
            dropout_high,
            max(dropout_low, current["dropout"] + direction * dropout_step),
        ), 2)
        neighbors.append(normalize_configuration(candidate))

    if current["branch_mode"] == "hybrid":
        for value in SEARCH_SPACE["fusion"]:
            if value != current["fusion"]:
                candidate = dict(current)
                candidate["fusion"] = value
                neighbors.append(normalize_configuration(candidate))

    unique_neighbors = []
    seen = {configuration_key(current)}
    for candidate in neighbors:
        key = configuration_key(candidate)
        if key not in seen:
            seen.add(key)
            unique_neighbors.append(candidate)
    return unique_neighbors


def _pareto_archive(records):
    """Retorna as configurações não dominadas em F1 e FLOPs."""
    if not records:
        return []
    return pareto_front(pd.DataFrame(records)).to_dict("records")


def _load_complete_records(frame):
    records = []
    if frame.empty:
        return records
    for _, saved in frame[frame.status == "complete"].iterrows():
        candidate = normalize_configuration(json.loads(saved.configuration))
        records.append({**saved.to_dict(), "candidate": candidate})
    return records


def _evaluate_and_save(candidate, evaluation, step, train_dataset, val_dataset, folds, search_seed, run_dir, logger, method):
    try:
        row = evaluate_configuration(
            candidate,
            train_dataset,
            val_dataset,
            folds,
            method,
            evaluation,
            results_dir=run_dir,
            seed_base=search_seed,
        )

        row["generation"] = step

        append_result(row, run_dir)

        logger.info(
            "Evaluation %s saved at local step %s; f1_macro=%s flops=%s",
            evaluation, step, row.get("f1_macro"), row.get("flops"),
        )

        return row
    except Exception as exc:
        row = failure_result(method, evaluation, search_seed, folds, candidate, exc, generation=step)
        append_result(row, run_dir)

        logger.exception("Evaluation %s (local step %s) failed", evaluation, step)

        return row

def _run_seed(search_seed, train_dataset, val_dataset, folds, initialization):
    method = f"{METHOD}_{initialization}"
    method_dir = config.OPTIMIZATION_RESULTS_DIR / method

    run_dir = method_dir / f"seed_{search_seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    evaluations_path = run_dir / f"{method}_evaluations.csv"

    prior = pd.read_csv(evaluations_path) if evaluations_path.exists() else pd.DataFrame()
    logger = get_search_logger(method, search_seed, reset=prior.empty)

    budget = config.OPTIMIZATION_EVALUATIONS

    logger.info(
        "Pareto local search seed %s started; fold=%s max_evaluations=%s prior_evaluations=%s",
        search_seed, config.OPTIMIZATION_FOLDS, budget, len(prior),
    )

    records = _load_complete_records(prior)
    attempted_keys = set()

    if not prior.empty:
        completed = prior[prior.status == "complete"]
        for raw_configuration in completed.configuration.dropna():
            attempted_keys.add(configuration_key(json.loads(raw_configuration)))

    next_evaluation = int(prior.evaluation.max()) + 1 if not prior.empty else 1

    step = 0
    if not prior.empty and "generation" in prior:
        generations = pd.to_numeric(prior["generation"], errors="coerce").dropna()
        if not generations.empty:
            step = int(generations.max())

    if not records and next_evaluation <= budget:
        baseline = initial_configuration(initialization, search_seed)
        row = _evaluate_and_save(
            baseline, next_evaluation, 0, train_dataset, val_dataset, folds,
            search_seed, run_dir, logger, method,
        )

        next_evaluation += 1
        if row["status"] == "complete":
            attempted_keys.add(configuration_key(baseline))
            records.append({**row, "candidate": baseline})

    if not records:
        logger.error("No successful starting configuration for seed %s", search_seed)
        return None

    expanded_keys = set()

    while next_evaluation <= budget:
        archive = _pareto_archive(records)
        available = [
            index for index, record in enumerate(archive)
            if configuration_key(record["candidate"]) not in expanded_keys
        ]

        if not available:
            break

        distances = crowding_distance(list(range(len(archive))), archive)
        selected_index = max(available, key=lambda index: distances[index])
        current_record = archive[selected_index]
        current = normalize_configuration(current_record["candidate"])
        current_key = configuration_key(current)
        expanded_keys.add(current_key)
        step += 1

        neighbors = [
            candidate for candidate in configuration_neighbors(current)
            if configuration_key(candidate) not in attempted_keys
        ]

        evaluated_neighbors = 0
        for candidate in neighbors:
            if next_evaluation > budget:
                break

            key = configuration_key(candidate)
            row = _evaluate_and_save(
                candidate, next_evaluation, step, train_dataset, val_dataset,
                folds, search_seed, run_dir, logger, method,
            )

            next_evaluation += 1
            attempted_keys.add(key)
            evaluated_neighbors += 1

            if row["status"] == "complete":
                records.append({**row, "candidate": candidate})

        logger.info(
            "Pareto-local step %s explored config=%s f1_macro=%s flops=%s; evaluated_neighbors=%s",
            step, current, current_record["f1_macro"], current_record["flops"], evaluated_neighbors,
        )

    frame = pd.read_csv(evaluations_path)
    save_search_artifacts(frame, method, run_dir)
    logger.info("Seed %s finished; evaluations=%s/%s", search_seed, len(frame), budget)
    final_archive = _pareto_archive(records)

    return max(
        final_archive,
        key=lambda record: (float(record["f1_macro"]), -float(record["flops"])),
    )


def run_local_search(initialization="reference"):
    """Executa a busca local a partir da referência ou de configurações aleatórias."""
    if initialization not in {"reference", "random"}:
        raise ValueError("initialization deve ser 'reference' ou 'random'.")

    train_dataset, val_dataset, folds = prepare_spatial_folds(config.OPTIMIZATION_FOLDS)
    method = f"{METHOD}_{initialization}"
    method_dir = config.OPTIMIZATION_RESULTS_DIR / method

    seed_dirs = []

    for search_seed in config.OPTIMIZATION_SEEDS:
        run_dir = method_dir / f"seed_{search_seed}"
        seed_dirs.append((search_seed, run_dir))
        incumbent = _run_seed(search_seed, train_dataset, val_dataset, folds, initialization)

        if incumbent is not None:
            print(f"Seed {search_seed}: F1 macro={incumbent['f1_macro']:.4f}; FLOPs={incumbent['flops']}")

    return summarize_seed_results(method, seed_dirs, method_dir)
