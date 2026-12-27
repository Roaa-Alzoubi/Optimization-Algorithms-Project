from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from objective import evaluate_params

RESULT_DIR = Path("reports/modeling")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

PARAM_NAMES = [
    "n_estimators",
    "max_depth",
    "min_samples_split",
    "min_samples_leaf",
    "max_features",
]

OPTIONS = [
    [100, 150, 200, 300, 400],
    [None, 10, 15, 20, 30],
    [2, 4, 6, 8, 10],
    [1, 2, 3, 4],
    ["sqrt", 0.5, 0.7, 1.0],
]

DIMENSIONS = len(PARAM_NAMES)


def decode(chromosome):
    return {
        name: OPTIONS[i][int(chromosome[i])]
        for i, name in enumerate(PARAM_NAMES)
    }


def random_individual(rng):
    return np.array([rng.integers(0, len(opts)) for opts in OPTIONS], dtype=int)


def tournament_select(population, fitnesses, rng, k=3):
    candidates = rng.choice(len(population), size=k, replace=False)
    best_idx = candidates[np.argmax(fitnesses[candidates])]
    return population[best_idx].copy()


def uniform_crossover(parent1, parent2, rng, crossover_rate=0.8):
    child1, child2 = parent1.copy(), parent2.copy()
    if rng.random() < crossover_rate:
        mask = rng.random(DIMENSIONS) < 0.5
        child1[mask] = parent2[mask]
        child2[mask] = parent1[mask]
    return child1, child2


def mutate(chromosome, rng, mutation_rate=0.25):
    mutated = chromosome.copy()
    for i in range(DIMENSIONS):
        if rng.random() < mutation_rate:
            choices = [idx for idx in range(len(OPTIONS[i])) if idx != mutated[i]]
            if choices:
                mutated[i] = rng.choice(choices)
    return mutated


def main():
    rng = np.random.default_rng(42)

    # 8 individuals * (1 initial + 4 evolved generations) = 40 evaluations
    pop_size = 8
    generations = 4
    budget = pop_size * (generations + 1)

    population = np.array([random_individual(rng) for _ in range(pop_size)])
    fitnesses = np.full(pop_size, -np.inf)

    best_score = -np.inf
    best_params = None

    history = []
    evaluation = 0

    print(f"Starting Genetic Algorithm (GA): {budget} evaluations")

    for gen in range(generations + 1):
        for i in range(pop_size):
            params = decode(population[i])
            score = evaluate_params(params)
            fitnesses[i] = score
            evaluation += 1

            history.append({
                "evaluation": evaluation,
                "generation": gen,
                "individual": i,
                "macro_f1": score,
                **params,
            })

            if score > best_score:
                best_score = score
                best_params = params.copy()

        print(f"Generation {gen}: Best Macro F1 = {best_score:.6f}")

        if gen == generations:
            break

        # Elitism: carry top 2 chromosomes unchanged to next generation
        elite_indices = np.argsort(fitnesses)[::-1][:2]
        next_population = [population[idx].copy() for idx in elite_indices]

        while len(next_population) < pop_size:
            p1 = tournament_select(population, fitnesses, rng, k=3)
            p2 = tournament_select(population, fitnesses, rng, k=3)
            c1, c2 = uniform_crossover(p1, p2, rng, crossover_rate=0.8)
            next_population.append(mutate(c1, rng, mutation_rate=0.25))
            if len(next_population) < pop_size:
                next_population.append(mutate(c2, rng, mutation_rate=0.25))

        population = np.array(next_population)

    results = pd.DataFrame(history)
    results.to_csv(RESULT_DIR / "ga_evaluation_history.csv", index=False)

    summary = {
        "algorithm": "GA",
        "evaluations": evaluation,
        "population_size": pop_size,
        "generations": generations,
        "best_macro_f1": float(best_score),
        "best_params": best_params,
    }

    with (RESULT_DIR / "ga_best_result.json").open("w") as f:
        json.dump(summary, f, indent=4)

    print("\nGA completed.")
    print("Evaluations:", evaluation)
    print("Best Macro F1:", round(best_score, 6))
    print("Best parameters:")
    print(json.dumps(best_params, indent=4))
    print("Results saved in:", RESULT_DIR)


if __name__ == "__main__":
    main()
