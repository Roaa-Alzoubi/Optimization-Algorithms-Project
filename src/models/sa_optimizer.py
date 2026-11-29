from pathlib import Path
import json
import math

import numpy as np
import pandas as pd

from objective import evaluate_params

RESULT_DIR = Path("reports/modeling")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

OPTIONS = [
    [100, 150, 200, 300, 400],
    [None, 10, 15, 20, 30],
    [2, 4, 6, 8, 10],
    [1, 2, 3, 4],
    ["sqrt", 0.5, 0.7, 1.0],
]


def decode(position):
    names = [
        "n_estimators",
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
        "max_features",
    ]

    params = {}

    for i, name in enumerate(names):
        choices = OPTIONS[i]
        index = int(round(position[i] * (len(choices) - 1)))
        index = max(0, min(index, len(choices) - 1))
        params[name] = choices[index]

    return params


def main():
    rng = np.random.default_rng(42)

    budget = 40
    temperature = 0.005
    cooling_rate = 0.90
    step_size = 0.18

    current_position = rng.random(5)
    current_params = decode(current_position)
    current_score = evaluate_params(current_params)

    best_position = current_position.copy()
    best_params = current_params.copy()
    best_score = current_score

    history = [{
        "evaluation": 1,
        "macro_f1": current_score,
        **current_params,
    }]

    print(f"Starting SA: {budget} evaluations")

    for evaluation in range(2, budget + 1):
        candidate_position = np.clip(
            current_position + rng.normal(0, step_size, 5),
            0.0,
            1.0,
        )

        candidate_params = decode(candidate_position)
        candidate_score = evaluate_params(candidate_params)

        difference = candidate_score - current_score

        if difference >= 0:
            accept = True
        else:
            probability = math.exp(
                max(-700, difference / temperature)
            )
            accept = rng.random() < probability

        if accept:
            current_position = candidate_position.copy()
            current_params = candidate_params.copy()
            current_score = candidate_score

        if candidate_score > best_score:
            best_position = candidate_position.copy()
            best_params = candidate_params.copy()
            best_score = candidate_score

        history.append({
            "evaluation": evaluation,
            "macro_f1": candidate_score,
            **candidate_params,
        })

        temperature *= cooling_rate

    pd.DataFrame(history).to_csv(
        RESULT_DIR / "sa_evaluation_history.csv",
        index=False,
    )

    summary = {
        "algorithm": "SA",
        "evaluations": len(history),
        "best_macro_f1": float(best_score),
        "best_params": best_params,
    }

    with (RESULT_DIR / "sa_best_result.json").open("w") as f:
        json.dump(summary, f, indent=4)

    print("\nSA completed.")
    print("Evaluations:", len(history))
    print("Best Macro F1:", round(best_score, 6))
    print("Best parameters:")
    print(json.dumps(best_params, indent=4))
    print("Results saved in:", RESULT_DIR)


if __name__ == "__main__":
    main()
