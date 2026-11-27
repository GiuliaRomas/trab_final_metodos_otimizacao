"""Random multiobjective architecture search across configured seeds."""
import random
from pathlib import Path

import pandas as pd

from configs import config
from utils.architecture_search import (
    append_result, evaluate_configuration, failure_result, get_search_logger, prepare_spatial_folds,
    sample_configuration, save_search_artifacts, summarize_seed_results,
)

def run_random_search():
    method = "random_search"
    train_dataset, val_dataset, folds = prepare_spatial_folds()
    
    seed_dirs = []

    for search_seed in config.OPTIMIZATION_SEEDS:
        method_dir = config.OPTIMIZATION_RESULTS_DIR / method
        run_dir = method_dir / f"seed_{search_seed}"
        run_dir.mkdir(parents=True, exist_ok=True)

        seed_dirs.append((search_seed, run_dir))
        path = run_dir / f"{method}_evaluations.csv"
        
        existing = pd.read_csv(path) if path.exists() else pd.DataFrame()
        
        start = len(existing)
        logger = get_search_logger(method, search_seed, reset=existing.empty)
        rng = random.Random(search_seed)
        
        for _ in range(start):
            sample_configuration(rng)
        
        logger.info("Random Search seed %s started; budget=%s resumed_evaluations=%s", search_seed, config.OPTIMIZATION_EVALUATIONS, start)
        
        for evaluation in range(start + 1, config.OPTIMIZATION_EVALUATIONS + 1):
            candidate = sample_configuration(rng)
            
            try:
                row = evaluate_configuration(
                    candidate, train_dataset, val_dataset, folds,
                    method, evaluation, results_dir=run_dir, seed_base=search_seed)
                
            except Exception as exc:
                row = failure_result(method, evaluation, search_seed, folds, candidate, exc)
                logger.exception("Evaluation %s failed", evaluation)

            append_result(row, run_dir)
<<<<<<< Updated upstream
            # print(search_seed, evaluation, row["status"], row.get("f1_macro"), row.get("flops"))
=======
            print(search_seed, evaluation, row["status"], row.get("f1_macro"), row.get("flops"))

>>>>>>> Stashed changes
            if row["status"] == "complete":
                logger.info("Evaluation %s saved; f1_macro=%s flops=%s", evaluation, row.get("f1_macro"), row.get("flops"))

        front = save_search_artifacts(pd.read_csv(path), method, run_dir)
        logger.info("Seed %s finished; pareto_solutions=%s", search_seed, len(front))

    method_dir = config.OPTIMIZATION_RESULTS_DIR / method
    return summarize_seed_results(method, seed_dirs, method_dir)
