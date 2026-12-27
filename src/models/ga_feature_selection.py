import json
import time
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
import common  # noqa: E402

SEED = 42
D = 128
POP_SIZE = 24
GENERATIONS = 15
TOURNAMENT_K = 3
CROSSOVER_PROB = 0.8
MUTATION_PROB = 1.0 / D
ELITISM = 2
LAMBDA_PENALTY = 0.05


def eval_chromosome(mask, Xtr, ytr, Xva, yva, cache):
    key = mask.tobytes()
    if key in cache:
        return cache[key]
    idx = np.where(mask == 1)[0]
    if len(idx) == 0:
        res = (-1.0, 0.0, 0)
        cache[key] = res
        return res
    clf = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
    clf.fit(Xtr[:, idx], ytr)
    f1 = f1_score(yva, clf.predict(Xva[:, idx]), average="macro")
    fitness = f1 - LAMBDA_PENALTY * (len(idx) / D)
    res = (float(fitness), float(f1), int(len(idx)))
    cache[key] = res
    return res


def tournament_select(pop, fitnesses, rng, k=TOURNAMENT_K):
    cand = rng.choice(len(pop), size=k, replace=False)
    best = cand[np.argmax([fitnesses[i] for i in cand])]
    return pop[best].copy()


def main():
    t_start = time.time()
    rng = np.random.default_rng(SEED)
    s0 = common.get_scenario("S0_baseline", ROOT)
    Xtr, ytr = s0["X_train"], s0["y_train"]
    Xva, yva = s0["X_val"], s0["y_val"]
    fnames = s0["feature_names"]

    # Initialize population with varied densities (20% to 70% ones)
    pop = []
    for i in range(POP_SIZE):
        p = 0.2 + 0.5 * (i / max(1, POP_SIZE - 1))
        chrom = (rng.random(D) < p).astype(np.int8)
        if chrom.sum() == 0:
            chrom[rng.integers(0, D)] = 1
        pop.append(chrom)

    cache = {}
    history = []
    best_chrom, best_fit, best_f1, best_k = None, -np.inf, 0.0, D

    for gen in range(1, GENERATIONS + 1):
        g_t0 = time.time()
        evals = [eval_chromosome(c, Xtr, ytr, Xva, yva, cache) for c in pop]
        fitnesses = [e[0] for e in evals]
        f1s = [e[1] for e in evals]
        ks = [e[2] for e in evals]

        order = np.argsort(fitnesses)[::-1]
        if fitnesses[order[0]] > best_fit:
            best_fit = fitnesses[order[0]]
            best_f1 = f1s[order[0]]
            best_k = ks[order[0]]
            best_chrom = pop[order[0]].copy()

        history.append({
            "generation": gen,
            "best_fitness": best_fit,
            "gen_best_fitness": fitnesses[order[0]],
            "best_val_macro_f1": best_f1,
            "best_k": best_k,
            "mean_fitness": float(np.mean(fitnesses)),
            "mean_k": float(np.mean(ks)),
            "gen_seconds": round(time.time() - g_t0, 2),
        })
        print(f"Gen {gen:02d}/{GENERATIONS} | best_fit={best_fit:.4f} | val_F1={best_f1:.4f} | k={best_k}/{D} | {history[-1]['gen_seconds']}s")

        if gen == GENERATIONS:
            break

        next_pop = [pop[i].copy() for i in order[:ELITISM]]
        while len(next_pop) < POP_SIZE:
            p1 = tournament_select(pop, fitnesses, rng)
            p2 = tournament_select(pop, fitnesses, rng)
            if rng.random() < CROSSOVER_PROB:
                mask_cx = rng.random(D) < 0.5
                c1 = np.where(mask_cx, p1, p2)
                c2 = np.where(mask_cx, p2, p1)
            else:
                c1, c2 = p1.copy(), p2.copy()

            for child in (c1, c2):
                mut = rng.random(D) < MUTATION_PROB
                child[mut] = 1 - child[mut]
                if child.sum() == 0:
                    child[rng.integers(0, D)] = 1
                next_pop.append(child)
                if len(next_pop) >= POP_SIZE:
                    break
        pop = next_pop

    total_time = round(time.time() - t_start, 2)
    sel_idx = np.where(best_chrom == 1)[0].tolist()
    sel_names = [fnames[i] for i in sel_idx]

    # Compare 200-tree RF on val (all 128 vs GA-selected)
    rf_all = RandomForestClassifier(200, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
    val_f1_all = float(f1_score(yva, rf_all.predict(Xva), average="macro"))

    rf_sel = RandomForestClassifier(200, random_state=SEED, n_jobs=-1).fit(Xtr[:, sel_idx], ytr)
    val_f1_sel = float(f1_score(yva, rf_sel.predict(Xva[:, sel_idx]), average="macro"))

    tab_dir = ROOT / "results/tables"
    fig_dir = ROOT / "results/figures"
    proc_dir = ROOT / "data/processed"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Save common.load_selected_features()-compatible JSON
    out_json = {
        "selected_idx": sel_idx,
        "selected_names": sel_names,
        "k": len(sel_idx),
        "total_features": D,
        "reduction_pct": round(100.0 * (1.0 - len(sel_idx) / D), 2),
        "lambda_penalty": LAMBDA_PENALTY,
        "best_fitness": round(best_fit, 6),
        "val_macro_f1_rf200_all128": round(val_f1_all, 6),
        "val_macro_f1_rf200_selected": round(val_f1_sel, 6),
        "total_seconds": total_time,
        "ga_settings": {
            "pop_size": POP_SIZE,
            "generations": GENERATIONS,
            "tournament_k": TOURNAMENT_K,
            "crossover_prob": CROSSOVER_PROB,
            "mutation_prob": round(MUTATION_PROB, 6),
            "elitism": ELITISM,
            "seed": SEED,
        },
    }
    (tab_dir / "ga_selected_features.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(tab_dir / "T6_ga_fs_history.csv", index=False)

    # T7: Selected features dataset + sensor/type breakdown
    base = common.load_base(ROOT)
    np.savez_compressed(
        proc_dir / "selected_features_dataset.npz",
        X=base["X"][:, sel_idx],
        y=base["y"],
        batch=base["batch"],
        split=base["split"],
        selected_idx=np.array(sel_idx, dtype=np.int32),
    )

    rows = []
    for idx_i, name in zip(sel_idx, sel_names):
        sensor, ftype = name.split("_", 1)
        rows.append({"feature_idx": idx_i, "feature_name": name, "sensor": sensor, "feature_type": ftype})
    sel_df = pd.DataFrame(rows)
    sel_df.to_csv(tab_dir / "T7_selected_features_list.csv", index=False)

    sensor_counts = sel_df["sensor"].value_counts().sort_index().rename_axis("sensor").reset_index(name="selected_count")
    sensor_counts.to_csv(tab_dir / "T7_sensor_breakdown.csv", index=False)

    summary_df = pd.DataFrame([
        {"subset": "All 128 Features", "n_features": D, "val_macro_f1_rf200": round(val_f1_all, 4)},
        {"subset": "GA Selected Features", "n_features": len(sel_idx), "val_macro_f1_rf200": round(val_f1_sel, 4)},
    ])
    summary_df.to_csv(tab_dir / "T7_feature_selection_summary.csv", index=False)

    # Convergence & sensor distribution figure
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].plot(hist_df["generation"], hist_df["best_val_macro_f1"], marker="o", label="GA best val macro-F1")
    ax[0].plot(hist_df["generation"], hist_df["best_fitness"], marker="s", ls="--", label="GA best fitness")
    ax[0].axhline(val_f1_all, color="k", ls=":", label=f"All 128 RF200 ({val_f1_all:.4f})")
    ax[0].set_xlabel("Generation")
    ax[0].set_ylabel("Score")
    ax[0].set_title(f"Binary GA Feature Selection ({len(sel_idx)}/128 features, {total_time}s)")
    ax[0].legend()

    all_sensors = [f"S{s:02d}" for s in range(1, 17)]
    counts = [int((sel_df["sensor"] == s).sum()) for s in all_sensors]
    ax[1].bar(all_sensors, counts, color="steelblue")
    ax[1].set_ylim(0, 8)
    ax[1].set_xlabel("Sensor")
    ax[1].set_ylabel("Selected Features (out of 8)")
    ax[1].set_title("Selected Features per Sensor (T7)")
    ax[1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(fig_dir / "fig_T6_ga_fs_convergence.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nDONE T6-T7 in {total_time}s | k={len(sel_idx)}/128 ({out_json['reduction_pct']}% reduction)")
    print(f"RF-200 val macro-F1: All 128 = {val_f1_all:.4f} | GA Selected = {val_f1_sel:.4f}")


if __name__ == "__main__":
    main()
