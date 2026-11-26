import json
import random

import pandas as pd

from configs import config
from utils.architecture_search import (
    append_result, crowding_distance, evaluate_configuration, failure_result,
    genetic_child, get_search_logger, nondominated_sort, prepare_spatial_folds, sample_configuration,
    save_search_artifacts, summarize_seed_results,
)


def _environmental_selection(population, size):
    fronts = nondominated_sort(population)
    selected = []

    for front in fronts:
        if len(selected) + len(front) <= size:
            selected.extend(front)
        else:
            distances = crowding_distance(front, population)
            selected.extend(sorted(front, key=distances.__getitem__, reverse=True)[:size - len(selected)])
            break

    return [population[i] for i in selected]


def _evaluate_candidate(candidate, number, generation, train_dataset, val_dataset, folds,
                        method, run_dir, search_seed, records, logger):
    row = evaluate_configuration(
        candidate, train_dataset, val_dataset, folds,
        method, number, results_dir=run_dir, seed_base=search_seed)
    row["generation"] = generation
    append_result(row, run_dir)
    row["candidate"] = candidate
    records.append(row)
    logger.info("Evaluation %s (generation %s) saved; f1_macro=%s flops=%s",
                number, generation, row["f1_macro"], row["flops"])
    return row


def _tournament_parent(population, fronts, distances, rng):
    first, second = (rng.sample(range(len(population)), 2)
                     if len(population) > 1 else (0, 0))
    first_rank = next(rank for rank, front in enumerate(fronts) if first in front)
    second_rank = next(rank for rank, front in enumerate(fronts) if second in front)
    winner = (first if (first_rank, -distances[first]) <
              (second_rank, -distances[second]) else second)
    return population[winner]["candidate"]


def run_nsga2():
    method = "nsga2"
    budget = config.OPTIMIZATION_EVALUATIONS
    population_size = config.NSGA2_POPULATION_SIZE
    train_dataset, val_dataset, folds = prepare_spatial_folds()
    seed_dirs = []

    for search_seed in config.OPTIMIZATION_SEEDS:
        method_dir = config.OPTIMIZATION_RESULTS_DIR / method
        run_dir = method_dir / f"seed_{search_seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        seed_dirs.append((search_seed, run_dir))

        rng = random.Random(search_seed)
        path = run_dir / f"{method}_evaluations.csv"
        prior = pd.read_csv(path) if path.exists() else pd.DataFrame()
        logger = get_search_logger(method, search_seed, reset=prior.empty)
        logger.info(
            "NSGA-II seed %s started; budget=%s population_size=%s generations=%s "
            "crossover_rate=%.2f mutation_rate=%.2f prior_evaluations=%s",
            search_seed, budget, population_size, config.NSGA2_GENERATIONS,
            config.NSGA2_CROSSOVER_RATE, config.NSGA2_MUTATION_RATE, len(prior))
        records = []
        
        if not prior.empty:
            for _, saved in prior[prior.status == "complete"].iterrows():
                records.append({**saved.to_dict(), "candidate": json.loads(saved.configuration)})
        population = _environmental_selection(records, population_size) if records else []
        next_evaluation = int(prior.evaluation.max()) + 1 if not prior.empty else 1

        if next_evaluation <= population_size:
            initial_end = min(population_size, budget)
            for number in range(next_evaluation, initial_end + 1):
                candidate = sample_configuration(rng)
                try:
                    population.append(_evaluate_candidate(
                        candidate, number, 0, train_dataset, val_dataset, folds,
                        method, run_dir, search_seed, records, logger))
                except Exception as exc:
                    append_result(failure_result(method, number, search_seed, folds,
                                                 candidate, exc, generation=0), run_dir)
                    logger.exception("Initial evaluation %s failed", number)
                    print(f"Falha seed {search_seed}, avaliacao {number}: {exc}")
            next_evaluation = initial_end + 1

        while population and next_evaluation <= budget:
            fronts = nondominated_sort(population)
            distances = {i: value for front in fronts
                         for i, value in crowding_distance(front, population).items()}

            offspring = []
            offset = (next_evaluation - population_size - 1) % population_size
            count = min(population_size - offset, budget - next_evaluation + 1)
            for _ in range(count):
                generation = (next_evaluation - 1) // population_size
                candidate = genetic_child(
                    _tournament_parent(population, fronts, distances, rng),
                    _tournament_parent(population, fronts, distances, rng), rng,
                    mutation_rate=config.NSGA2_MUTATION_RATE,
                    crossover_rate=config.NSGA2_CROSSOVER_RATE)
                try:
                    offspring.append(_evaluate_candidate(
                        candidate, next_evaluation, generation, train_dataset,
                        val_dataset, folds, method, run_dir, search_seed,
                        records, logger))
                except Exception as exc:
                    append_result(failure_result(method, next_evaluation, search_seed,
                                                 folds, candidate, exc,
                                                 generation=generation), run_dir)
                    logger.exception("Evaluation %s (generation %s) failed",
                                     next_evaluation, generation)
                    print(f"Falha seed {search_seed}, avaliacao {next_evaluation}: {exc}")
                next_evaluation += 1
            population = _environmental_selection(population + offspring, population_size)

        if path.exists():
            front = save_search_artifacts(pd.read_csv(path), method, run_dir)
            logger.info("Seed %s finished; pareto_solutions=%s", search_seed, len(front))

    method_dir = config.OPTIMIZATION_RESULTS_DIR / method
    return summarize_seed_results(method, seed_dirs, method_dir)
