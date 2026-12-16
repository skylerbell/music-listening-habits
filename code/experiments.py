"""Step 3: tune, train and compare every model; writes results/results.json.
Every fit is cached in results/cache/, so a run that hits its time limit picks up where it stopped:
    python3 experiments.py [seconds]"""
import itertools, json, os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             precision_recall_fscore_support, r2_score)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from build_dataset import ALL_FEATURES, FEATURES
from ml import PCA, OneScoreSoftmax, Ridge, SoftmaxRegression

warnings.filterwarnings("ignore", category=ConvergenceWarning)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
BUDGET, T0 = (float(sys.argv[1]) if len(sys.argv) > 1 else float("inf")), time.time()

CLASSIFIERS = {   # name: (model, hyperparameter grid searched by cross-validation). Each grid was widened past
                 # any edge where the best value landed, until the best sat inside it or the scores flattened.
    "softmax": (lambda lam: SoftmaxRegression(lam=lam), {"lam": [0, 1e-4, 1e-3, 1e-2, 1e-1]}),
    # liblinear's dual solver visits the plays in random order and stops at max_iter, so it gets a fixed seed:
    # without one, reruns differ in the third decimal
    "linear_svm": (lambda C: LinearSVC(C=C, loss="hinge", dual=True, max_iter=20000, random_state=0),
                   {"C": [0.001, 0.01, 0.1, 1, 10]}),
    "rbf_svm": (lambda C, gamma: SVC(C=C, gamma=gamma, cache_size=1000),
                {"C": [0.3, 1, 3, 10], "gamma": [0.001, 0.003, 0.01, 0.03]}),
    "mlp": (lambda width, alpha: MLPClassifier(hidden_layer_sizes=(width,), alpha=alpha, max_iter=300, random_state=0),
            {"width": [4, 8, 16, 32], "alpha": [1e-4, 1e-3, 1e-2, 1e-1]}),
}
REGRESSORS = {
    "ridge": (lambda lam: Ridge(lam), {"lam": [10, 100, 1e3, 1e4, 1e5]}),
    "mlp_reg": (lambda width: MLPRegressor(hidden_layer_sizes=(width,), alpha=1e-3, max_iter=300, random_state=0),
                {"width": [4, 8, 16, 32]}),
}
FEATURE_SETS = {"When": FEATURES["When"], "When+How": FEATURES["When"] + FEATURES["How"],
                "What": FEATURES["What"], "All": ALL_FEATURES}

d = pd.read_parquet(os.path.join(ROOT, "data", "dataset.parquet"))
tr, te = d[d.split == "train"].reset_index(drop=True), d[d.split == "test"].reset_index(drop=True)
# cached fits are filed under a fingerprint of the dataset, so changing the data never reuses stale results
FINGERPRINT = format(int(pd.util.hash_pandas_object(d, index=False).sum()) % 2**32, "08x")
CACHE = os.path.join(RES, "cache", FINGERPRINT)
os.makedirs(CACHE, exist_ok=True)
edges = np.linspace(0, len(tr), 6).astype(int)     # 5 consecutive chunks of the training months
FOLDS = [(np.arange(edges[k]), np.arange(edges[k], edges[k + 1])) for k in range(1, 5)]  # fit on 1..k, validate on k+1


def macro(y, p):
    return float(f1_score(y, p, average="macro"))


def zscore(A, B):
    """Standardize with the mean and spread of the fitting rows A only."""
    mu, sd = A.mean(axis=0), A.std(axis=0)
    sd[sd == 0] = 1
    return (A - mu) / sd, (B - mu) / sd


def cached(key, run):
    path = os.path.join(CACHE, key + ".json")
    if os.path.exists(path):
        return json.load(open(path))
    if time.time() - T0 > BUDGET:
        raise TimeoutError
    t0 = time.time()
    out = run()
    out["seconds"] = round(time.time() - t0, 2)
    json.dump(out, open(path, "w"))
    print(f"{time.time() - T0:6.0f}s  {key}  ({out['seconds']}s)", flush=True)
    return out


def fit_predict(make, params, cols, fit_rows, pred_rows, target):
    A, B = zscore(fit_rows[cols].values, pred_rows[cols].values)
    model = make(**params)
    if target == "y":   # class weights: each class counts equally, so late skips aren't ignored
        model.fit(A, fit_rows.y.values, sample_weight=compute_sample_weight("balanced", fit_rows.y.values))
    else:
        model.fit(A, fit_rows.r.values)
    return model, model.predict(A), model.predict(B)


def grid(g):
    return [dict(zip(g, vals)) for vals in itertools.product(*g.values())]


def tag(name, params):
    return name + "_" + "_".join(f"{k}{v}" for k, v in params.items())


def tune(name, make, g, target):
    """Forward-chaining CV: score every setting on each validation chunk; keep the best mean."""
    table = []
    for params in grid(g):
        scores = []
        for k, (a, b) in enumerate(FOLDS):
            def run(a=a, b=b):
                _, _, pv = fit_predict(make, params, ALL_FEATURES, tr.iloc[a], tr.iloc[b], target)
                yv = tr.iloc[b]
                return {"score": macro(yv.y, pv) if target == "y" else float(r2_score(yv.r, pv))}
            scores.append(cached(f"cv_{tag(name, params)}_f{k}", run)["score"])
        table.append({"params": params, "folds": scores, "mean": float(np.mean(scores)), "std": float(np.std(scores))})
    return table, max(table, key=lambda t: t["mean"])["params"]


def describe(y, p):
    y, p = np.asarray(y), np.asarray(p)
    P, R, F, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    return {"macro_f1": macro(y, p), "acc": float(accuracy_score(y, p)), "precision": P.tolist(), "recall": R.tolist(),
            "f1": F.tolist(), "confusion": confusion_matrix(y, p, labels=[0, 1, 2]).tolist(),
            "binary_acc": float(((y < 2) == (p < 2)).mean()), "binary_f1_skip": float(f1_score(y < 2, p < 2))}


try:
    out = {"cv": {}, "best": {}, "test": {}, "train_macro_f1": {}, "ablation": {}}
    # 1) tune every classifier on the training months only
    for name, (make, g) in CLASSIFIERS.items():
        out["cv"][name], out["best"][name] = tune(name, make, g, "y")
    # 2) baselines on the test months
    out["test"]["majority"] = describe(te.y, np.full(len(te), np.bincount(tr.y).argmax()))
    out["test"]["same_as_last_song"] = describe(te.y, te.prev_y)
    # 3) final fit of each classifier on all training months, scored once on the test months; then the ablation
    preds_all = {}
    for name, (make, g) in CLASSIFIERS.items():
        for fs, cols in FEATURE_SETS.items():
            def run(make=make, name=name, cols=cols, fs=fs):
                model, ptr, pte = fit_predict(make, out["best"][name], cols, tr, te, "y")
                res = {"train_macro_f1": macro(tr.y, ptr), "test_macro_f1": macro(te.y, pte)}
                if fs == "All":
                    res["pred"] = pte.tolist()
                    if name == "softmax":
                        res.update(W=model.W.tolist(), b=model.b.tolist(), loss=model.loss_, iters=len(model.loss_))
                return res
            r = cached(f"final_{tag(name, out['best'][name])}_{fs}", run)
            out["ablation"].setdefault(name, {})[fs] = r["test_macro_f1"]
            if fs == "All":
                out["test"][name] = describe(te.y, r["pred"])
                preds_all[name] = np.array(r["pred"])
                out["train_macro_f1"][name] = r["train_macro_f1"]
                if name == "softmax":
                    out["softmax"] = {k: r[k] for k in ("W", "b", "loss", "iters")}
    # 4) regression on r, and what happens when its guesses are cut into the three classes
    out["regression"] = {}
    class_mean_r = [float(tr.r[tr.y == c].mean()) for c in range(3)]
    for name, (make, g) in REGRESSORS.items():
        table, best = tune(name, make, g, "r")
        def run_final(make=make, best=best):
            _, _, pte = fit_predict(make, best, ALL_FEATURES, tr, te, "r")
            _, _, pv = fit_predict(make, best, ALL_FEATURES, tr.iloc[FOLDS[-1][0]], tr.iloc[FOLDS[-1][1]], "r")
            return {"pred": pte.tolist(), "val_pred": pv.tolist()}
        r = cached(f"final_{tag(name, best)}", run_final)
        pte, pv, yv = np.array(r["pred"]), np.array(r["val_pred"]), tr.y.values[FOLDS[-1][1]]
        if name == "ridge":
            ridge_pred = pte
        mid = [(class_mean_r[0] + class_mean_r[1]) / 2, (class_mean_r[1] + class_mean_r[2]) / 2]
        cut = lambda p, c: np.where(p >= c[1], 2, np.where(p < c[0], 0, 1))
        qs = np.quantile(pv, np.linspace(0.01, 0.99, 99))      # tune the two cut points on the last validation chunk
        tuned = max(((a, b) for a in qs for b in qs if b > a), key=lambda c: macro(yv, cut(pv, c)))
        out["regression"][name] = {
            "cv": table, "best": best, "test_r2": float(r2_score(te.r, pte)),
            "test_mae": float(mean_absolute_error(te.r, pte)),
            "macro_f1_nearest_class_mean": macro(te.y, cut(pte, mid)), "cuts_nearest_mean": mid,
            "macro_f1_tuned_cuts": macro(te.y, cut(pte, tuned)), "cuts_tuned": [float(tuned[0]), float(tuned[1])],
            "test_tuned_cuts": describe(te.y.values, cut(pte, tuned)),     # full scores, for the results table
            "pred_hist": np.histogram(np.clip(pte, 0, 1), np.linspace(0, 1, 11))[0].tolist(),
            "true_hist": np.histogram(te.r, np.linspace(0, 1, 11))[0].tolist(),
            "share_pred_between_0.1_0.9": float(((pte >= 0.1) & (pte < 0.9)).mean()),
            "share_true_between_0.1_0.9": float(((te.r >= 0.1) & (te.r < 0.9)).mean())}
    out["class_mean_r"] = class_mean_r
    # 5) PCA of the training features (no labels used)
    A, _ = zscore(tr[ALL_FEATURES].values, te[ALL_FEATURES].values)
    pca = PCA(2).fit(A)
    idx = np.random.default_rng(0).choice(len(tr), 3000, replace=False)
    out["pca"] = {"var_ratio": pca.var_ratio.tolist(), "components": pca.components.tolist(),
                  "z": pca.transform(A[idx]).round(3).tolist(), "y": tr.y.values[idx].tolist()}
    # 6) hypothesis tests (the report derives each one before testing it)
    # (a) the floor: the best rule that sees only my last outcome. With transitions A[i, k] = P(next = k | last = i)
    #     and class shares pi, the class-balanced Bayes rule picks argmax_k A[i, k] / pi[k] (the plain one argmax_k A[i, k])
    pi = np.bincount(tr.y, minlength=3) / len(tr)
    A_tr = pd.crosstab(tr.prev_y, tr.y).reindex(index=range(3), columns=range(3), fill_value=0).values.astype(float)
    A_tr /= A_tr.sum(axis=1, keepdims=True)
    rule_bal, rule_01 = (A_tr / pi).argmax(axis=1), A_tr.argmax(axis=1)
    out["markov"] = {"A": A_tr.tolist(), "prior": pi.tolist(), "rule_balanced": rule_bal.tolist(),
                     "rule_01": rule_01.tolist()}
    out["test"]["markov_01"] = describe(te.y, rule_01[te.prev_y.values])

    # (b) is a model's gain over "same as last song" bigger than chance? Resample whole test days (so skip streaks stay
    #     together) 2,000 times and keep the middle 95% of each difference.
    days = te.start_local.dt.strftime("%Y-%m-%d").values
    blocks = [np.flatnonzero(days == x) for x in np.unique(days)]

    def resamples(B=2000):
        rng = np.random.default_rng(0)
        return [np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]) for _ in range(B)]

    def f1_per_class(y, p):
        cm = np.bincount(3 * y + p, minlength=9).reshape(3, 3)
        return 2 * np.diag(cm) / np.maximum(cm.sum(axis=0) + cm.sum(axis=1), 1)

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    def run_boot():
        y, base = te.y.values, te.prev_y.values.astype(int)
        res = {m: {"macro_f1": [], "d_macro_f1": [], "d_late_f1": [], "d_acc": []} for m in preds_all}
        res["same_as_last_song"] = {"macro_f1": []}
        for ii in resamples():
            yb, bb = y[ii], base[ii]
            fb = f1_per_class(yb, bb)
            res["same_as_last_song"]["macro_f1"].append(fb.mean())
            for m, p in preds_all.items():
                fm = f1_per_class(yb, p[ii])
                res[m]["macro_f1"].append(fm.mean())
                res[m]["d_macro_f1"].append(fm.mean() - fb.mean())
                res[m]["d_late_f1"].append(fm[1] - fb[1])
                res[m]["d_acc"].append((yb == p[ii]).mean() - (yb == bb).mean())
        return {"n_days": len(blocks), "ci": {m: {k: ci(v) for k, v in r_.items()} for m, r_ in res.items()}}
    out["bootstrap"] = cached("bootstrap_decisions", run_boot)

    # (c) information budget: test log-loss, in bits, of calibrated softmax regressions (no class weights) on each
    #     group of inputs. The prior's log-loss minus a model's is a lower bound on what those inputs tell about the outcome.
    INFO_SETS = {"Last outcome": None, "When": FEATURES["When"], "What": FEATURES["What"], "How": FEATURES["How"],
                 "When+How": FEATURES["When"] + FEATURES["How"], "All": ALL_FEATURES}

    def run_info():
        y = te.y.values
        bits, p_all = {"Prior": -np.log2(pi[y])}, None
        for g, cols in INFO_SETS.items():
            if cols is None:   # my last outcome, one-hot (completed is the baseline)
                Xa, Xb = np.eye(3)[tr.prev_y.values][:, :2], np.eye(3)[te.prev_y.values][:, :2]
            else:
                Xa, Xb = tr[cols].values, te[cols].values
            Za, Zb = zscore(Xa, Xb)
            m = SoftmaxRegression(lam=1e-4, iters=5000).fit(Za, tr.y.values)
            P = m.predict_proba(Zb)
            bits[g] = -np.log2(P[np.arange(len(y)), y])
            if g == "All":
                p_all, iters_all = P, len(m.loss_)
        pairs = {g: ("Prior", g) for g in INFO_SETS}
        pairs.update({"All over Last outcome": ("Last outcome", "All"),
                      "When+How over Last outcome": ("Last outcome", "When+How"), "All over When+How": ("When+How", "All")})
        boots = {k: [] for k in pairs}
        for ii in resamples():
            for k, (a, b) in pairs.items():
                boots[k].append(bits[a][ii].mean() - bits[b][ii].mean())
        return {"prior_bits": float(bits["Prior"].mean()),
                "gain": {k: float(bits[a].mean() - bits[b].mean()) for k, (a, b) in pairs.items()},
                "gain_ci": {k: ci(v) for k, v in boots.items()}, "iters_all": iters_all, "p_test_all": p_all.round(5).tolist()}
    info = cached("information", run_info)
    out["information"] = {k: v for k, v in info.items() if k != "p_test_all"}

    # (d) the regression, derived: squared loss is minimized by E[r | x] = sum_c P(c | x) E[r | c], so calibrated class
    #     probabilities times the class means of r should reproduce what the ridge regression predicts.
    e_r = np.array(info["p_test_all"]) @ np.array(class_mean_r)
    keep = np.random.default_rng(0).choice(len(te), 3000, replace=False)
    out["regression_link"] = {
        "corr_ridge_vs_derived": float(np.corrcoef(ridge_pred, e_r)[0, 1]), "r2_derived": float(r2_score(te.r, e_r)),
        "share_derived_between_0.1_0.9": float(((e_r >= 0.1) & (e_r < 0.9)).mean()),
        "sample_ridge": ridge_pred[keep].round(4).tolist(), "sample_derived": e_r[keep].round(4).tolist(),
        "sample_y": te.y.values[keep].tolist()}
    # (e) where each model and "same as last song" disagree, and who is right. Under the balanced loss a model changes a
    #     decision only when its extra information moves argmax_k P(k | x) / pi_k away from the floor's answer.
    def run_flips():
        y, base = te.y.values, te.prev_y.values.astype(int)
        res = {}
        for m, p in preds_all.items():
            p = np.asarray(p, dtype=int)
            flip = p != base
            res[m] = {"n": int(len(y)), "n_flip": int(flip.sum()),
                      "flip_to": np.bincount(p[flip], minlength=3).tolist(),           # what the model says instead
                      "model_right": int((flip & (p == y)).sum()), "base_right": int((flip & (base == y)).sum()),
                      "gain_by_class": np.bincount(y[flip & (p == y)], minlength=3).tolist(),     # model right, floor wrong
                      "loss_by_class": np.bincount(y[flip & (base == y)], minlength=3).tolist()}  # floor right, model wrong
        return res
    out["flips"] = cached("flips", run_flips)
    # (f) the input I removed: "time since the last song" also counted pauses during the song itself (build_dataset.py).
    #     What would it add back? Calibrated softmax on All vs All + that gap (bits), and the balanced softmax's decisions.
    def run_leak():
        y = te.y.values
        g_tr, g_te = np.log1p(tr.gap_s.fillna(1e5).values), np.log1p(te.gap_s.fillna(1e5).values)
        sets = {"All": (tr[ALL_FEATURES].values, te[ALL_FEATURES].values),
                "All + gap": (np.c_[tr[ALL_FEATURES].values, g_tr], np.c_[te[ALL_FEATURES].values, g_te])}
        bits, dec = {}, {}
        for g, (Xa, Xb) in sets.items():
            Za, Zb = zscore(Xa, Xb)
            P = SoftmaxRegression(lam=1e-4, iters=5000).fit(Za, tr.y.values).predict_proba(Zb)
            bits[g] = -np.log2(P[np.arange(len(y)), y])
            m = SoftmaxRegression(lam=out["best"]["softmax"]["lam"]).fit(
                Za, tr.y.values, sample_weight=compute_sample_weight("balanced", tr.y.values))
            dec[g] = describe(y, m.predict(Zb))
        boots = [bits["All"][ii].mean() - bits["All + gap"][ii].mean() for ii in resamples()]
        return {"gain_bits": float(bits["All"].mean() - bits["All + gap"].mean()), "gain_ci": ci(boots),
                "macro_f1": {g: v["macro_f1"] for g, v in dec.items()}, "late_f1": {g: v["f1"][1] for g, v in dec.items()}}
    out["leak_check"] = cached("leak_check", run_leak)
    # (g) baselines the report needs: the floor's own training and validation scores; every rule that sees only my last
    #     outcome (3^3 = 27 of them) scored by macro-F1, to check that the balanced Bayes rule is also best by the score
    #     I report; and a random guesser that draws classes with the training shares (200 draws, fixed seed)
    def run_baselines():
        ytr, btr = tr.y.values, tr.prev_y.values.astype(int)
        rules = ["".join(map(str, r_)) for r_ in itertools.product(range(3), repeat=3)]
        rule_val = {}
        for r_ in rules:
            lut = np.array([int(ch) for ch in r_])
            rule_val[r_] = float(np.mean([macro(ytr[b], lut[btr[b]]) for _, b in FOLDS]))
        val = [macro(ytr[b], btr[b]) for _, b in FOLDS]
        rng = np.random.default_rng(0)
        y = te.y.values
        sims = [describe(y, rng.choice(3, size=len(y), p=pi)) for _ in range(200)]
        return {"floor_train_macro_f1": macro(ytr, btr), "floor_val_macro_f1": float(np.mean(val)),
                "floor_val_sd": float(np.std(val)), "one_fact_rules_val_macro_f1": rule_val,
                "random_macro_f1": float(np.mean([s["macro_f1"] for s in sims])),
                "random_acc": float(np.mean([s["acc"] for s in sims])),
                "random_f1": np.mean([s["f1"] for s in sims], axis=0).tolist()}
    out["baselines"] = cached("baselines", run_baselines)

    # (h) does a flexible model find information the linear softmax misses? The chosen MLP, refit without class weights
    #     so its probabilities are honest, scored in bits on the test months against the calibrated softmax (paired)
    def run_mlp_bits():
        y = te.y.values
        Za, Zb = zscore(tr[ALL_FEATURES].values, te[ALL_FEATURES].values)
        bp = out["best"]["mlp"]
        mlp = MLPClassifier(hidden_layer_sizes=(bp["width"],), alpha=bp["alpha"], max_iter=300, random_state=0)
        mlp.fit(Za, tr.y.values)
        sm = SoftmaxRegression(lam=1e-4, iters=5000).fit(Za, tr.y.values)
        b_mlp = -np.log2(np.clip(mlp.predict_proba(Zb)[np.arange(len(y)), y], 1e-15, 1))
        b_sm = -np.log2(np.clip(sm.predict_proba(Zb)[np.arange(len(y)), y], 1e-15, 1))
        prior = -np.log2(pi[y])
        diff = [b_sm[ii].mean() - b_mlp[ii].mean() for ii in resamples()]
        return {"mlp_bits_removed": float(prior.mean() - b_mlp.mean()),
                "softmax_bits_removed": float(prior.mean() - b_sm.mean()),
                "mlp_minus_softmax": float(b_sm.mean() - b_mlp.mean()), "ci": ci(diff)}
    out["mlp_bits"] = cached("mlp_bits", run_mlp_bits)
    # (i) the shape of the state. Any 3-class softmax is exactly z = (-g, h, +g) + const with
    #     g = (z_finish - z_early)/2 (one score from skipping to finishing) and h = z_late - (z_early + z_finish)/2
    #     (the late term). The one-score softmax keeps g and makes h a constant. Compare the free and the one-score
    #     softmax by validation bits (forward-chaining folds), then on the test months, and refit the one-score
    #     softmax with the outcomes in the two wrong orders.
    GRAD_MODELS = {"free softmax": lambda: SoftmaxRegression(lam=1e-4, iters=5000),
                   "one-score softmax": lambda: OneScoreSoftmax(lam=1e-4, iters=5000)}
    def bits_of(model, Za, ya, Zb, yb):
        m = model.fit(Za, ya)
        return -np.log2(np.clip(m.predict_proba(Zb)[np.arange(len(yb)), yb], 1e-15, 1)), m
    for name, mk in GRAD_MODELS.items():
        for k, (a, b) in enumerate(FOLDS):
            def run(mk=mk, a=a, b=b):
                fa, fb = tr.iloc[a], tr.iloc[b]
                Za, Zb = zscore(fa[ALL_FEATURES].values, fb[ALL_FEATURES].values)
                bb, _ = bits_of(mk(), Za, fa.y.values, Zb, fb.y.values)
                pf = np.bincount(fa.y, minlength=3) / len(fa)
                return {"bits_removed": float(-np.log2(pf[fb.y.values]).mean() - bb.mean())}
            cached(f"gradval_{name.replace(' ', '_')}_f{k}", run)
    def run_gradient():
        y = te.y.values
        Za, Zb = zscore(tr[ALL_FEATURES].values, te[ALL_FEATURES].values)
        prior = -np.log2(pi[y])
        val = {n: [cached(f"gradval_{n.replace(' ', '_')}_f{k}", None)["bits_removed"] for k in range(4)] for n in GRAD_MODELS}
        bits, models = {}, {}
        for n, mk in GRAD_MODELS.items():
            bits[n], models[n] = bits_of(mk(), Za, tr.y.values, Zb, y)
        orders = {}
        for oname, order in {"late<early<completed": (1, 0, 2), "early<completed<late": (0, 2, 1)}.items():
            orders[oname], _ = bits_of(OneScoreSoftmax(order=order, lam=1e-4, iters=5000), Za, tr.y.values, Zb, y)
        pairs = {"free_minus_onescore": (bits["one-score softmax"], bits["free softmax"])}
        for oname in orders:
            pairs[f"natural_minus_{oname}"] = (orders[oname], bits["one-score softmax"])
        boots = {k: [] for k in pairs}
        for ii in resamples():
            for k, (a_, b_) in pairs.items():
                boots[k].append(a_[ii].mean() - b_[ii].mean())
        W = np.array(models["free softmax"].W)
        g_w, beta = (W[:, 2] - W[:, 0]) / 2, W[:, 1] - (W[:, 0] + W[:, 2]) / 2
        gap = bits["one-score softmax"] - bits["free softmax"]
        g1 = models["one-score softmax"].score(Za)
        return {"val_bits_removed": {n: float(np.mean(v)) for n, v in val.items()},
                "val_bits_sd": {n: float(np.std(v)) for n, v in val.items()},
                "test_bits_removed": {n: float(prior.mean() - b_.mean()) for n, b_ in bits.items()},
                "order_test_bits_removed": {o: float(prior.mean() - b_.mean()) for o, b_ in orders.items()},
                "diff": {k: float(a_.mean() - b_.mean()) for k, (a_, b_) in pairs.items()},
                "diff_ci": {k: ci(v) for k, v in boots.items()},
                "gap_by_class": [float(gap[y == c].mean()) for c in range(3)],
                "gap_contrib_by_class": [float((gap * (y == c)).mean()) for c in range(3)],
                "p_late_on_late": {n: float(models[n].predict_proba(Zb)[y == 1, 1].mean()) for n in GRAD_MODELS},
                "g_weights": g_w.tolist(), "beta": beta.tolist(), "onescore_w": models["one-score softmax"].w.tolist(),
                "onescore_b": models["one-score softmax"].b.tolist(),
                "cos_gw_beta": float(g_w @ beta / np.linalg.norm(g_w) / np.linalg.norm(beta)),
                "corr_onescore_pc1_train": float(np.corrcoef(g1, pca.transform(Za)[:, 0])[0, 1]),
                "sd_g_test": float(np.std(Zb @ g_w)), "sd_h_test": float(np.std(Zb @ beta))}
    out["gradient"] = cached("gradient_models", run_gradient)
    # decisions: the one-score softmax with balanced class weights, penalty by forward-chaining CV
    os_make = lambda lam: OneScoreSoftmax(lam=lam)
    os_table, os_best = tune("onescore", os_make, {"lam": [0, 1e-4, 1e-3, 1e-2, 1e-1]}, "y")
    def run_os_final():
        _, ptr, pte = fit_predict(os_make, os_best, ALL_FEATURES, tr, te, "y")
        return {"pred": pte.tolist(), "train_macro_f1": macro(tr.y, ptr)}
    ro = cached(f"final_{tag('onescore', os_best)}", run_os_final)
    p_os = np.array(ro["pred"], dtype=int)
    def run_os_boot():
        y, base, p_sm = te.y.values, te.prev_y.values.astype(int), preds_all["softmax"]
        res = {k: [] for k in ("d_macro_vs_floor", "d_late_vs_floor", "d_macro_vs_softmax", "d_late_vs_softmax")}
        for ii in resamples():
            fo, fb, fs = f1_per_class(y[ii], p_os[ii]), f1_per_class(y[ii], base[ii]), f1_per_class(y[ii], p_sm[ii])
            res["d_macro_vs_floor"].append(fo.mean() - fb.mean()); res["d_late_vs_floor"].append(fo[1] - fb[1])
            res["d_macro_vs_softmax"].append(fo.mean() - fs.mean()); res["d_late_vs_softmax"].append(fo[1] - fs[1])
        return {"ci": {k: ci(v) for k, v in res.items()}}
    out["gradient"]["decisions"] = {"cv": os_table, "best": os_best, "train_macro_f1": ro["train_macro_f1"],
                                    "test": describe(te.y, p_os), **cached("onescore_bootstrap", run_os_boot)}
    out["features"], out["n_train"], out["n_test"] = ALL_FEATURES, len(tr), len(te)
    json.dump(out, open(os.path.join(RES, "results.json"), "w"))
    print("\nDONE. test macro-F1:", {k: round(v["macro_f1"], 3) for k, v in out["test"].items()})
    print("best settings:", out["best"])
    print("regression:", {k: {m: round(v[m], 3) for m in ("test_r2", "macro_f1_nearest_class_mean", "macro_f1_tuned_cuts")}
                          for k, v in out["regression"].items()})
except TimeoutError:
    print("time budget used up; run again to continue")
