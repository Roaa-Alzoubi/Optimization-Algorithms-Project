
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

RF_SPACE = {"n_estimators": (50, 250), "max_depth": (3, 40), "min_samples_split": (2, 20), "min_samples_leaf": (1, 10), "max_features": (0.03, 0.30)}

def decode_rf(u):
    u = np.clip(np.asarray(u, float), 0, 1)
    return {"n_estimators": int(50 + u[0] * 200),
            "max_depth": None if u[1] > 0.9 else int(3 + u[1] / 0.9 * 37),
            "min_samples_split": int(2 + u[2] * 18), "min_samples_leaf": int(1 + u[3] * 9),
            "max_features": round(0.03 + u[4] * 0.27, 4), "class_weight": "balanced" if u[5] > 0.5 else None}

def make_rf_objective(Xtr, ytr, Xva, yva, seed=0):
    cache, log = {}, []
    def obj(u):
        p = decode_rf(u); key = tuple((k, str(v)) for k, v in sorted(p.items()))
        t0 = time.time()
        if key not in cache:
            m = RandomForestClassifier(**p, random_state=seed, n_jobs=-1).fit(Xtr, ytr)
            cache[key] = 1.0 - f1_score(yva, m.predict(Xva), average="macro")
        log.append({"params": p, "objective": cache[key], "seconds": time.time() - t0, "cached": time.time() - t0 < 1e-3})
        return cache[key]
    obj.log = log
    return obj

def pso(objective, dim, budget, n_particles=6, seed=0, w=0.7, c1=1.5, c2=1.5, vmax=0.3):
    rng = np.random.default_rng(seed); X = rng.random((n_particles, dim)); V = np.zeros_like(X)
    pbest, pbest_f = X.copy(), np.full(n_particles, np.inf); gbest, gbest_f = X[0].copy(), np.inf; hist, ev = [], 0
    while ev < budget:
        for i in range(n_particles):
            if ev >= budget: break
            f = objective(X[i]); ev += 1
            if f < pbest_f[i]: pbest_f[i], pbest[i] = f, X[i].copy()
            if f < gbest_f: gbest_f, gbest = f, X[i].copy()
            hist.append({"eval": ev, "objective": f, "best_so_far": gbest_f})
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        V = np.clip(w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X), -vmax, vmax); X = np.clip(X + V, 0, 1)
    return gbest, gbest_f, hist

def sa(objective, dim, budget, seed=0, T0=0.01, Tend=0.0005, sigma=0.15):
    rng = np.random.default_rng(seed); x = rng.random(dim); f = objective(x); best_x, best_f = x.copy(), f
    hist = [{"eval": 1, "objective": f, "best_so_far": best_f}]
    for t in range(1, budget):
        T = T0 * (Tend / T0) ** (t / (budget - 1)); cand = np.clip(x + rng.normal(0, sigma, len(x)), 0, 1); fc = objective(cand)
        if fc < f or rng.random() < np.exp(-(fc - f) / T): x, f = cand, fc
        if fc < best_f: best_x, best_f = cand.copy(), fc
        hist.append({"eval": t + 1, "objective": fc, "best_so_far": best_f})
    return best_x, best_f, hist
