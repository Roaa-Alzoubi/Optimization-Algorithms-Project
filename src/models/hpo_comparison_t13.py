import json
import time
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
import common  # noqa: E402
import hpo     # noqa: E402

BUDGET = 36
SEEDS = [42, 123, 777]


def ga_continuous(objective, dim, budget, pop_size=6, seed=0, cx_prob=0.8, mut_prob=0.25, mut_sigma=0.15):
    rng = np.random.default_rng(seed)
    pop = rng.random((pop_size, dim))
    hist, ev = [], 0
    best_x, best_f = pop[0].copy(), np.inf

    while ev < budget:
        fit = np.full(len(pop), np.inf)
        for i in range(len(pop)):
            if ev >= budget:
                break
            f = objective(pop[i])
            fit[i] = f
            ev += 1
            if f < best_f:
                best_f, best_x = f, pop[i].copy()
            hist.append({"eval": ev, "objective": f, "best_so_far": best_f})
        if ev >= budget:
            break

        order = np.argsort(fit)
        next_pop = [pop[order[0]].copy(), pop[order[1]].copy()]  # elitism=2
        while len(next_pop) < pop_size:
            def tourn():
                c = rng.choice(len(pop), size=3, replace=False)
                return pop[c[np.argmin(fit[c])]].copy()
            p1, p2 = tourn(), tourn()
            if rng.random() < cx_prob:
                alpha = rng.random(dim)
                c1 = np.clip(alpha * p1 + (1 - alpha) * p2, 0, 1)
                c2 = np.clip(alpha * p2 + (1 - alpha) * p1, 0, 1)
            else:
                c1, c2 = p1.copy(), p2.copy()
            for child in (c1, c2):
                mask = rng.random(dim) < mut_prob
                child[mask] = np.clip(child[mask] + rng.normal(0, mut_sigma, mask.sum()), 0, 1)
                next_pop.append(child)
                if len(next_pop) >= pop_size:
                    break
        pop = np.array(next_pop)
    return best_x, best_f, hist


def main():
    s0 = common.get_scenario("S0_baseline", ROOT)
    Xtr, ytr = s0["X_train"], s0["y_train"]
    Xva, yva = s0["X_val"], s0["y_val"]
    Xte, yte = s0["X_test"], s0["y_test"]

    algos = {"GA": ga_continuous, "PSO": hpo.pso, "SA": hpo.sa}
    runs = []
    histories = {name: [] for name in algos}
    best_seed42 = {}

    for seed in SEEDS:
        for name, fn in algos.items():
            obj = hpo.make_rf_objective(Xtr, ytr, Xva, yva, seed=seed)
            t0 = time.time()
            bx, bf, hist = fn(obj, 6, BUDGET, seed=seed)
            dt = time.time() - t0
            params = hpo.decode_rf(bx)

            clf = RandomForestClassifier(**params, random_state=seed, n_jobs=-1).fit(Xtr, ytr)
            preds = clf.predict(Xte)
            te_acc = float(accuracy_score(yte, preds))
            te_f1 = float(f1_score(yte, preds, average="macro"))
            val_f1 = float(1.0 - bf)

            runs.append({
                "algorithm": name,
                "seed": seed,
                "val_macro_f1": round(val_f1, 4),
                "hist_test_accuracy": round(te_acc, 4),
                "hist_test_macro_f1": round(te_f1, 4),
                "total_seconds": round(dt, 2),
                "evaluations": len(hist),
                "params": json.dumps(params),
            })
            hdf = pd.DataFrame(hist)
            hdf["seed"] = seed
            histories[name].append(hdf)

            if seed == 42:
                best_seed42[name] = {
                    "val_macro_f1": round(val_f1, 4),
                    "hist_test_macro_f1": round(te_f1, 4),
                    "total_seconds": round(dt, 2),
                    "params": params,
                }
            print(f"{name} | seed={seed} | val_F1={val_f1:.4f} | test_F1={te_f1:.4f} | {dt:.2f}s")

    runs_df = pd.DataFrame(runs)
    summary_df = (
        runs_df.groupby("algorithm")[["val_macro_f1", "hist_test_accuracy", "hist_test_macro_f1", "total_seconds"]]
        .agg(["mean", "std"])
    )
    summary_df.columns = ["_".join(c) for c in summary_df.columns]
    summary_df = summary_df.reset_index().round(4)

    tab_dir = ROOT / "results/tables"
    fig_dir = ROOT / "results/figures"
    runs_df.to_csv(tab_dir / "T13_hpo_fair_comparison_runs.csv", index=False)
    summary_df.to_csv(tab_dir / "T13_hpo_fair_comparison_summary.csv", index=False)
    (tab_dir / "T13_hpo_best_models.json").write_text(json.dumps(best_seed42, indent=2), encoding="utf-8")

    # Plot convergence (mean +/- std across seeds), stability, and runtime
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    colors = {"GA": "C2", "PSO": "C0", "SA": "C3"}

    for name in algos:
        all_h = pd.concat(histories[name], ignore_index=True)
        all_h["best_f1"] = 1.0 - all_h["best_so_far"]
        grp = all_h.groupby("eval")["best_f1"]
        m, s = grp.mean(), grp.std().fillna(0)
        ax[0].plot(m.index, m.values, label=name, color=colors[name], lw=2)
        ax[0].fill_between(m.index, m.values - s.values, m.values + s.values, color=colors[name], alpha=0.15)
    ax[0].set_xlabel("Objective Evaluations (Budget = 36)")
    ax[0].set_ylabel("Best-so-far Validation Macro-F1")
    ax[0].set_title("T13 Convergence (Mean ± Std, 3 Seeds)")
    ax[0].legend()

    for i, name in enumerate(["GA", "PSO", "SA"]):
        sub = runs_df[runs_df["algorithm"] == name]
        ax[1].bar(i, sub["val_macro_f1"].mean(), yerr=sub["val_macro_f1"].std(), color=colors[name], capsize=5)
        ax[2].bar(i, sub["total_seconds"].mean(), yerr=sub["total_seconds"].std(), color=colors[name], capsize=5)

    ax[1].set_xticks([0, 1, 2])
    ax[1].set_xticklabels(["GA", "PSO", "SA"])
    ax[1].set_ylim(0.96, 1.0)
    ax[1].set_ylabel("Val Macro-F1")
    ax[1].set_title("Multi-Seed Stability (3 Seeds)")

    ax[2].set_xticks([0, 1, 2])
    ax[2].set_xticklabels(["GA", "PSO", "SA"])
    ax[2].set_ylabel("Search Time (s)")
    ax[2].set_title("Total Search Time (36 Evals)")

    plt.tight_layout()
    plt.savefig(fig_dir / "fig_T13_hpo_convergence_stability.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("\n=== T13 Summary ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
