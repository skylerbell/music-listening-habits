"""Step 5: export what every report figure plots, as CSV and JSON in figures/data/, for the MATLAB scripts in matlab/.
Only aggregates and samples of model outputs leave this script (no raw plays, no track names).
    cd code && python3 export_figdata.py"""
import json, os
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from build_dataset import ALL_FEATURES, N_LAGS
from ml import SoftmaxRegression, PCA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures", "data")
os.makedirs(OUT, exist_ok=True)
d = pd.read_parquet(os.path.join(ROOT, "data", "dataset.parquet"))
S = json.load(open(os.path.join(ROOT, "data", "dataset_summary.json")))
R = json.load(open(os.path.join(ROOT, "results", "results.json")))
tr, te = d[d.split == "train"].reset_index(drop=True), d[d.split == "test"].reset_index(drop=True)
meta = {}


def csv(name, df):
    df.to_csv(os.path.join(OUT, name + ".csv"), index=False, float_format="%.6g")


# the inputs in the report's three parts: history with the song (6), last ten outcomes (11), the moment (9)
PARTS = [("history with the song", ["log_track_plays", "log_artist_plays", "track_past_r", "first_track",
                                    "first_artist", "liked"]),
         ("last ten outcomes", [f"prev{k}_skip" for k in range(1, N_LAGS + 1)] + ["prev1_late"]),
         ("the moment", ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "shuffle", "start_after_skip",
                         "start_picked", "start_back", "start_other"])]
LABEL = {"log_track_plays": "plays of this track", "log_artist_plays": "plays of this artist",
         "track_past_r": "track's past r", "first_track": "first play of track", "first_artist": "first play of artist",
         "liked": "liked", "prev1_late": "last one was late", "hour_sin": "hour (sin)", "hour_cos": "hour (cos)",
         "dow_sin": "weekday (sin)", "dow_cos": "weekday (cos)", "shuffle": "shuffle on",
         "start_after_skip": "began after a skip", "start_picked": "I picked it", "start_back": "I went back",
         "start_other": "other start"}
LABEL.update({f"prev{k}_skip": f"skip {k} back" for k in range(1, N_LAGS + 1)})
assert sorted(sum([f for _, f in PARTS], [])) == sorted(ALL_FEATURES)

# ---- timeline: plays per week by outcome, modeling year
t0 = d.start_local.min().normalize()
wk = ((d.start_local - t0).dt.days // 7).clip(upper=51)
cnt = d.assign(wk=wk).groupby(["wk", "y"]).size().unstack(fill_value=0).reindex(index=range(52), columns=[0, 1, 2],
                                                                                fill_value=0)
split_wk = int(wk[d.split == "test"].min())
csv("timeline", pd.DataFrame({"week": cnt.index, "early": cnt[0].values, "late": cnt[1].values,
                              "finish": cnt[2].values, "test": (cnt.index >= split_wk).astype(int)}))
months = pd.date_range(t0 + pd.offsets.MonthBegin(1), d.start_local.max(), freq="MS")
csv("timeline_months", pd.DataFrame({"x": [(m - t0).days / 7 for m in months], "label": [f"{m:%b}" for m in months]}))
meta["timeline"] = {"split_week": split_wk, "n_train": len(tr), "n_test": len(te)}

# ---- labels: the fraction heard for every play by outcome, and EM on the training skips
tau = S["tau"]
late_edges = np.r_[tau, np.arange(0.05, 1.0001, 0.025)]
h_late, _ = np.histogram(d.r[d.y == 1], late_edges)
csv("labels_late", pd.DataFrame({"left": late_edges[:-1], "right": late_edges[1:], "count": h_late}))
x = tr.r[tr.y < 2].values
e2 = np.linspace(0, 0.3, 121)
h2, _ = np.histogram(x, e2)
csv("labels_em_hist", pd.DataFrame({"left": e2[:-1], "right": e2[1:], "density": h2 / (len(x) * (e2[1] - e2[0]))}))
meta["labels"] = {"n_early": int((d.y == 0).sum()), "n_late": int((d.y == 1).sum()), "n_finish": int((d.y == 2).sum()),
                  "n": len(d), "tau": tau, "tau_seconds": S["tau_seconds_at_median_length"],
                  "mu": S["gmm"]["mu"], "var": S["gmm"]["var"], "pi": S["gmm"]["pi"], "n_skips_train": len(x)}

# ---- floor: what follows each outcome in the training months, the shares, and the Bayes rule
A, prior = np.array(R["markov"]["A"]), np.array(R["markov"]["prior"])
csv("floor", pd.DataFrame({"row": ["all plays", "after an early skip", "after a late skip", "after a finish"],
                           "early": np.r_[prior[0], A[:, 0]], "late": np.r_[prior[1], A[:, 1]],
                           "finish": np.r_[prior[2], A[:, 2]], "rule": [-1] + list(R["markov"]["rule_balanced"])}))

# ---- making-of: gradient descent, and validation macro-F1 as each method gets more flexible
csv("gd_loss", pd.DataFrame({"step": np.arange(1, len(R["softmax"]["loss"]) + 1), "J": R["softmax"]["loss"]}))
for m, keys in (("softmax", ["lam"]), ("rbf_svm", ["C", "gamma"]), ("mlp", ["width", "alpha"])):
    csv("cv_" + m, pd.DataFrame([{**{k: t["params"][k] for k in keys}, "mean": t["mean"], "std": t["std"]}
                                 for t in R["cv"][m]]))
meta["making_of"] = {"best": R["best"], "ref": max(t["mean"] for t in R["cv"]["softmax"])}

# ---- what the model adds beyond persistence: shares of the uncertainty, skip memory, calls against the floor
I, L0 = R["information"], R["information"]["prior_bits"]
rows = [("alone", "my last outcome", "Last outcome"), ("alone", "the clock", "When"),
        ("alone", "my history with the song", "What"),
        ("step", "my last outcome", "Last outcome"),
        ("step", "+ the rest of the last ten outcomes and the moment", "When+How over Last outcome"),
        ("step", "+ my history with the song", "All over When+How")]
csv("info", pd.DataFrame([{"block": b, "label": lab, "share": 100 * I["gain"][k] / L0,
                           "lo": 100 * I["gain_ci"][k][0] / L0, "hi": 100 * I["gain_ci"][k][1] / L0}
                          for b, lab, k in rows]))
meta["info"] = {"prior_bits": L0, "eff": [2 ** L0, 2 ** (L0 - I["gain"]["Last outcome"]), 2 ** (L0 - I["gain"]["All"])]}
W = np.array(R["softmax"]["W"])
lags = [R["features"].index(f"prev{k}_skip") for k in range(1, N_LAGS + 1)]
csv("memory", pd.DataFrame({"lag": range(1, N_LAGS + 1), "early": W[lags, 0], "late": W[lags, 1],
                            "finish": W[lags, 2]}))
base, BS = R["test"]["same_as_last_song"], R["bootstrap"]["ci"]
calls = []
for m, name in (("softmax", "softmax"), ("linear_svm", "linear SVM"), ("rbf_svm", "RBF SVM"), ("mlp", "MLP")):
    t = R["test"][m]
    calls.append({"model": name,
                  "d_macro": t["macro_f1"] - base["macro_f1"], "d_macro_lo": BS[m]["d_macro_f1"][0],
                  "d_macro_hi": BS[m]["d_macro_f1"][1],
                  "d_late": t["f1"][1] - base["f1"][1], "d_late_lo": BS[m]["d_late_f1"][0],
                  "d_late_hi": BS[m]["d_late_f1"][1],
                  "d_acc": 100 * (t["acc"] - base["acc"]), "d_acc_lo": 100 * BS[m]["d_acc"][0],
                  "d_acc_hi": 100 * BS[m]["d_acc"][1]})
csv("calls", pd.DataFrame(calls))

# ---- the fraction heard: ridge against the rewritten softmax, and the hedge
L = R["regression_link"]
csv("reg_scatter", pd.DataFrame({"derived": L["sample_derived"], "ridge": L["sample_ridge"], "y": L["sample_y"]}))
rg = R["regression"]
csv("reg_hist", pd.DataFrame({"center": 0.05 + 0.1 * np.arange(10), "actual": rg["ridge"]["true_hist"],
                              "ridge": rg["ridge"]["pred_hist"], "mlp": rg["mlp_reg"]["pred_hist"]}))
meta["reg"] = {"corr": L["corr_ridge_vs_derived"], "r2_ridge": rg["ridge"]["test_r2"], "r2_mlp": rg["mlp_reg"]["test_r2"]}

# ---- one dimension: calibrated test states in the triangle, the one-score curve, PCA against the one score
G = R["gradient"]
mu, sd = tr[ALL_FEATURES].values.mean(0), tr[ALL_FEATURES].values.std(0)
sd[sd == 0] = 1
Za, Zb = (tr[ALL_FEATURES].values - mu) / sd, (te[ALL_FEATURES].values - mu) / sd
P = SoftmaxRegression(lam=1e-4, iters=5000).fit(Za, tr.y.values).predict_proba(Zb)
CORN = np.array([[0, 0], [0.5, np.sqrt(3) / 2], [1, 0]])            # early, late, finish; side 1
g = np.linspace(-9, 9, 1200)
Zc = np.outer(g, [-1, 0, 1]) + np.array(G["onescore_b"])
Pc = np.exp(Zc - Zc.max(1, keepdims=True))
Pc /= Pc.sum(1, keepdims=True)
sub = np.random.default_rng(1).choice(len(P), 3000, replace=False)
dist = cKDTree(Pc @ CORN).query(P[sub] @ CORN)[0]
csv("ternary_states", pd.DataFrame({"p_early": P[sub, 0], "p_late": P[sub, 1], "p_finish": P[sub, 2], "dist": dist}))
csv("ternary_curve", pd.DataFrame({"p_early": Pc[:, 0], "p_late": Pc[:, 1], "p_finish": Pc[:, 2]}))
pca = PCA(2).fit(Za)
z_tr = Za @ np.array(G["onescore_w"])
sign = 1.0 if np.corrcoef(pca.transform(Za)[:, 0], z_tr)[0, 1] > 0 else -1.0     # PC1 signed toward finishing
idx = np.random.default_rng(0).choice(len(tr), 1800, replace=False)
csv("pca_scatter", pd.DataFrame({"pc1": sign * pca.transform(Za[idx])[:, 0], "score": z_tr[idx], "y": tr.y.values[idx]}))
V = pca.components.copy()
V[0] *= sign
load = []
for part, feats in PARTS:
    for f in feats:
        j = ALL_FEATURES.index(f)
        load.append({"part": part, "label": LABEL[f], "pc1": V[0, j], "pc2": V[1, j]})
csv("pca_loadings", pd.DataFrame(load))
meta["one_dim"] = {"corr_pc1_score": abs(float(np.corrcoef(pca.transform(Za)[:, 0], z_tr)[0, 1])),
                   "var_ratio": [float(v) for v in pca.var_ratio[:2]],
                   "share_near": float(np.mean(dist < 0.03))}

json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
print("wrote", sorted(os.listdir(OUT)))
print(json.dumps(meta["one_dim"]), json.dumps(meta["info"]))
