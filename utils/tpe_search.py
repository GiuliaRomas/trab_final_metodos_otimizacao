"""Optuna TPE multiobjective architecture search across configured seeds."""
from functools import partial

import pandas as pd

from configs import config
from utils.architecture_search import (
    append_result, evaluate_configuration, failure_result, get_search_logger, prepare_spatial_folds,
    save_search_artifacts, summarize_seed_results, suggest_configuration,
)


def _evaluate_trial(trial, train_dataset, val_dataset, folds, method, run_dir,
                    search_seed, logger):
    candidate = suggest_configuration(trial)
    evaluation = trial.number + 1
    try:
        row = evaluate_configuration(
            candidate, train_dataset, val_dataset, folds,
            method, evaluation, results_dir=run_dir, seed_base=search_seed)
    except Exception as exc:
        trial.set_user_attr("failure", f"{type(exc).__name__}: {exc}")
        append_result(failure_result(method, evaluation, search_seed, folds,
                                     candidate, exc), run_dir)
        logger.exception("Trial %s failed", evaluation)
        raise
    append_result(row, run_dir)
    logger.info("Trial %s saved; f1_macro=%s flops=%s", evaluation,
                row["f1_macro"], row["flops"])
    trial.set_user_attr("run_id", row["run_id"])
    trial.set_user_attr("parameters", row["parameters"])
    return row["f1_macro"], row["flops"]


def run_tpe_search():
    import optuna

    method = "tpe"
    train_dataset, val_dataset, folds = prepare_spatial_folds()
    seed_dirs = []
    for search_seed in config.OPTIMIZATION_SEEDS:
        method_dir = config.OPTIMIZATION_RESULTS_DIR / method
        run_dir = method_dir / f"seed_{search_seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        seed_dirs.append((search_seed, run_dir))
        storage = f"sqlite:///{(run_dir / 'study.sqlite3').as_posix()}"
        study = optuna.create_study(
            study_name=f"convnext_swin_seed_{search_seed}",
            directions=["maximize", "minimize"], storage=storage, load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=search_seed, multivariate=True, group=True))
        logger = get_search_logger(method, search_seed, reset=not study.trials)
        logger.info("TPE seed %s started; budget=%s prior_trials=%s",
                    search_seed, config.OPTIMIZATION_EVALUATIONS, len(study.trials))

        remaining = max(0, config.OPTIMIZATION_EVALUATIONS - len(study.trials))
        if remaining:
            objective = partial(
                _evaluate_trial, train_dataset=train_dataset,
                val_dataset=val_dataset, folds=folds, method=method,
                run_dir=run_dir, search_seed=search_seed, logger=logger)
            study.optimize(objective, n_trials=remaining)
        results_path = run_dir / f"{method}_evaluations.csv"
        if results_path.exists():
            front = save_search_artifacts(pd.read_csv(results_path), method, run_dir)
            logger.info("Seed %s finished; pareto_solutions=%s", search_seed, len(front))
    method_dir = config.OPTIMIZATION_RESULTS_DIR / method
    return summarize_seed_results(method, seed_dirs, method_dir)
