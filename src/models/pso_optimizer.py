from pathlib import Path
import json

import numpy as np
import pandas as pd

from objective import evaluate_params

RESULT_DIR = Path("reports/modeling")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

DIMENSIONS = 5

OPTIONS = [
    [100, 150, 200, 300, 400],
    [None, 10, 15, 20, 30],
    [2, 4, 6, 8, 10],
    [1, 2, 3, 4],
    ["sqrt", 0.5, 0.7, 1.0],
]


def decode(position):
    params = {}

    names = [
        "n_estimators",
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
        "max_features",
    ]

    for i, name in enumerate(names):
        choices = OPTIONS[i]
        index = int(round(position[i] * (len(choices) - 1)))
        index = max(0, min(index, len(choices) - 1))
        params[name] = choices[index]

    return params


def main():
    rng = np.random.default_rng(42)

    n_particles = 8
    iterations = 4
    budget = n_particles * (iterations + 1)

    positions = rng.random((n_particles, DIMENSIONS))
    velocities = np.zeros((n_particles, DIMENSIONS))

    personal_best_positions = positions.copy()
    personal_best_scores = np.full(n_particles, -np.inf)

    global_best_position = None
    global_best_score = -np.inf
    global_best_params = None

    history = []

    inertia = 0.7
    cognitive = 1.5
    social = 1.5

    evaluation = 0

    print(f"Starting PSO: {budget} evaluations")

    for iteration in range(iterations + 1):
        for i in range(n_particles):
            params = decode(positions[i])
            score = evaluate_params(params)
            evaluation += 1

            history.append({
                "evaluation": evaluation,
                "iteration": iteration,
                "particle": i,
                "macro_f1": score,
                **params,
            })

            if score > personal_best_scores[i]:
                personal_best_scores[i] = score
                personal_best_positions[i] = positions[i].copy()

            if score > global_best_score:
                global_best_score = score
                global_best_position = positions[i].copy()
                global_best_params = params.copy()

        print(
            f"Iteration {iteration}: "
            f"Best Macro F1 = {global_best_score:.6f}"
        )

        if iteration == iterations:
            break

        for i in range(n_particles):
            r1 = rng.random(DIMENSIONS)
            r2 = rng.random(DIMENSIONS)

            velocities[i] = (
                inertia * velocities[i]
                + cognitive * r1
                * (personal_best_positions[i] - positions[i])
                + social * r2
                * (global_best_position - positions[i])
            )

            positions[i] = np.clip(
                positions[i] + velocities[i],
                0.0,
                1.0,
            )

    results = pd.DataFrame(history)
    results.to_csv(
        RESULT_DIR / "pso_evaluation_history.csv",
        index=False,
    )

    summary = {
        "algorithm": "PSO",
        "evaluations": evaluation,
        "particles": n_particles,
        "iterations": iterations,
        "best_macro_f1": float(global_best_score),
        "best_params": global_best_params,
    }

    with (RESULT_DIR / "pso_best_result.json").open("w") as f:
        json.dump(summary, f, indent=4)

    print("\nPSO completed.")
    print("Evaluations:", evaluation)
    print("Best Macro F1:", round(global_best_score, 6))
    print("Best parameters:")
    print(json.dumps(global_best_params, indent=4))
    print("Results saved in:", RESULT_DIR)


if __name__ == "__main__":
    main()
