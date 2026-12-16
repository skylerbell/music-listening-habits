"""Step 5: every number the report quotes, written as LaTeX macros to report/numbers.tex, straight from data/ and
results/results.json, so no number in the report is typed by hand. (The figures are drawn in MATLAB from the CSV files
that export_figdata.py writes; see matlab/make_figures.m.)"""
import json, os
import numpy as np, pandas as pd
from build_dataset import ALL_FEATURES, N_LAGS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(ROOT, "report")
MODELS = ["softmax", "linear_svm", "rbf_svm", "mlp"]
NAMES = {"majority": "always 'finish'", "same_as_last_song": "same as last song", "softmax": "softmax",
         "linear_svm": "linear SVM", "rbf_svm": "RBF SVM", "mlp": "MLP"}
d = pd.read_parquet(os.path.join(ROOT, "data", "dataset.parquet"))
S = json.load(open(os.path.join(ROOT, "data", "dataset_summary.json")))
LOG = json.load(open(os.path.join(ROOT, "data", "build_log.json")))
R = json.load(open(os.path.join(ROOT, "results", "results.json")))
best_model = max(MODELS, key=lambda m: max(t["mean"] for t in R["cv"][m]))     # chosen by validation, not test
prior = np.array(R["markov"]["prior"])
W, feats = np.array(R["softmax"]["W"]), R["features"]
lags = [feats.index(f"prev{k}_skip") for k in range(1, N_LAGS + 1)]
I, P = R["information"], R["pca"]
reg, L = R["regression"], R["regression_link"]

# numbers.tex: every number the report quotes, as LaTeX macros
def i(n):
    return f"{int(n):,}".replace(",", "{,}")


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}\\%"


TAG = {"softmax": "Softmax", "linear_svm": "LinSVM", "rbf_svm": "RBF", "mlp": "MLP",
       "majority": "Majority", "same_as_last_song": "Persist", "markov_01": "MarkovZeroOne"}
SETTAG = {"When": "When", "When+How": "WhenHow", "What": "What", "All": "All"}
N = {"nRaw": i(LOG["raw_audio_rows"]), "nMusic": i(LOG["music_rows"]), "nDup": i(LOG["duplicates_removed"]),
     "nZero": i(LOG["zero_length_removed"]), "nPlays": i(LOG["plays"]), "nMoved": i(LOG["plays_moved_off_eastern"]),
     "nWindow": i(S["window_plays"]), "nDropped": i(sum(S["dropped_not_a_decision"].values())),
     "nExamples": i(S["examples"]), "nTrain": i(S["train"]), "nTest": i(S["test"]), "nFeatures": str(S["n_features"]),
     "tauVal": f"{S['tau']:.4f}", "tauSec": f"{S['tau_seconds_at_median_length']:.1f}",
     "medLen": f"{S['median_length_s']:.0f}", "emIters": str(S["gmm"]["em_iterations"]),
     "nSkipsTrain": i(S["gmm"]["n_skips"]), "muEarly": f"{S['gmm']['mu'][0]:.4f}", "muLate": f"{S['gmm']['mu'][1]:.3f}",
     "shareEarly": pct(S["class_share_all"][0]), "shareLate": pct(S["class_share_all"][1]),
     "shareDone": pct(S["class_share_all"][2]), "lenAPI": i(S["length_source"].get("api", 0)),
     "lenMedian": i(S["length_source"].get("median_finished", 0)), "lenNone": i(S["length_source"].get("none", 0)),
     "likedShare": pct(S["liked_share"], 0), "firstShare": pct(S["first_play_share"], 1),
     "pastRFill": f"{S['past_r_fill']:.2f}", "flagAgree": pct(S["agrees_with_spotify_skipped_flag"], 0),
     "gdIters": i(R["softmax"]["iters"]), "pcaOne": pct(P["var_ratio"][0], 0), "pcaTwo": pct(P["var_ratio"][1], 0),
     "bestModel": NAMES[best_model]}
for split in ("train", "test"):
    for c, nm in enumerate(("Early", "Late", "Done")):
        N[f"n{nm}{split.capitalize()}"] = i(S["class_counts"][split][c])
for m, tg in TAG.items():
    t = R["test"][m]
    N[f"testF{tg}"], N[f"testAcc{tg}"], N[f"binAcc{tg}"] = f"{t['macro_f1']:.3f}", pct(t["acc"]), pct(t["binary_acc"])
    for c, nm in enumerate(("Early", "Late", "Done")):
        N[f"f{nm}{tg}"], N[f"rec{nm}{tg}"] = f"{t['f1'][c]:.2f}", pct(t["recall"][c], 0)
    if m in MODELS:
        bt = max(R["cv"][m], key=lambda r: r["mean"])
        N[f"cvF{tg}"], N[f"cvSD{tg}"], N[f"trainF{tg}"] = f"{bt['mean']:.3f}", f"{bt['std']:.3f}", f"{R['train_macro_f1'][m]:.3f}"
        for s, stg in SETTAG.items():
            N[f"abl{tg}{stg}"] = f"{R['ablation'][m][s]:.3f}"
B = R["best"]
N.update(bestLam=f"{B['softmax']['lam']:g}", bestLinC=f"{B['linear_svm']['C']:g}", bestRbfC=f"{B['rbf_svm']['C']:g}",
         bestRbfGamma=f"{B['rbf_svm']['gamma']:g}", bestMlpWidth=str(B["mlp"]["width"]),
         bestMlpAlpha=f"{B['mlp']['alpha']:g}", bestRidgeLam=f"{reg['ridge']['best']['lam']:g}",
         bestMlpRegWidth=str(reg["mlp_reg"]["best"]["width"]))
for m, tg in (("ridge", "Ridge"), ("mlp_reg", "MlpReg")):
    N[f"rTwo{tg}"], N[f"mae{tg}"] = f"{reg[m]['test_r2']:.2f}", f"{reg[m]['test_mae']:.2f}"
    N[f"fTuned{tg}"], N[f"fMid{tg}"] = f"{reg[m]['macro_f1_tuned_cuts']:.3f}", f"{reg[m]['macro_f1_nearest_class_mean']:.3f}"
    tt = reg[m]["test_tuned_cuts"]                       # tuned cuts, scored like the classifiers (results table)
    N[f"testAccTuned{tg}"] = pct(tt["acc"])
    N[f"fEarlyTuned{tg}"], N[f"fLateTuned{tg}"], N[f"fDoneTuned{tg}"] = (f"{x:.2f}" for x in tt["f1"])
    N[f"shareMidPred{tg}"] = pct(reg[m]["share_pred_between_0.1_0.9"], 0)
N["shareMidTrue"] = pct(reg["ridge"]["share_true_between_0.1_0.9"], 0)
for k, word in enumerate(["One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten"][:N_LAGS]):
    N[f"lag{word}Early"], N[f"lag{word}Done"] = f"{W[lags[k], 0]:+.2f}", f"{W[lags[k], 2]:+.2f}"
# extra numbers the report and slides quote: test-month class mix, EM means in seconds, dropped endings,
# how flat each search is near its best, regression cut points, and individual softmax weights
cnt = S["class_counts"]
for split in ("train", "test"):
    for c, nm in enumerate(("Early", "Late", "Done")):
        N[f"share{nm}{split.capitalize()}"] = pct(cnt[split][c] / sum(cnt[split]))
N["muEarlySec"] = f"{S['gmm']['mu'][0] * S['median_length_s']:.1f}"
N["muLateSec"] = f"{S['gmm']['mu'][1] * S['median_length_s']:.0f}"
N["nSoftmaxParams"] = str((S["n_features"] + 1) * 3)
drop = S["dropped_not_a_decision"]
named = {"nDropPaused": "unexpected-exit-while-paused", "nDropLogout": "logout", "nDropRemote": "remote"}
for k, v in named.items():
    N[k] = i(drop.get(v, 0))
N["nDropOther"] = i(sum(drop.values()) - sum(drop.get(v, 0) for v in named.values()))
for m in MODELS:
    ranked = sorted((r["mean"] for r in R["cv"][m]), reverse=True)
    N[f"cvTopGap{TAG[m]}"] = f"{ranked[0] - ranked[4]:.3f}"
for c, nm in enumerate(("Early", "Late", "Done")):
    N[f"meanR{nm}"] = f"{R['class_mean_r'][c]:.2f}"
for m, tg in (("ridge", "Ridge"), ("mlp_reg", "MlpReg")):
    N[f"cutLow{tg}"], N[f"cutHigh{tg}"] = (f"{x:.2f}" for x in reg[m]["cuts_tuned"])
    N[f"midLow{tg}"], N[f"midHigh{tg}"] = (f"{x:.2f}" for x in reg[m]["cuts_nearest_mean"])
fi = {f: k for k, f in enumerate(feats)}
for f, tg in (("start_after_skip", "AfterSkip"), ("prev1_late", "PrevLate"), ("shuffle", "Shuffle"), ("track_past_r", "PastR"),
              ("log_track_plays", "TrackPlays"), ("start_picked", "Picked"), ("first_track", "FirstTrack")):
    for c, nm in enumerate(("Early", "Late", "Done")):
        N[f"w{tg}{nm}"] = f"{W[fi[f], c]:+.2f}"
N["wWhenMax"] = f"{np.abs(W[[fi[f] for f in ('hour_sin', 'hour_cos', 'dow_sin', 'dow_cos')]]).max():.2f}"
N["wLikedMax"] = f"{np.abs(W[fi['liked']]).max():.2f}"
# numbers for the hypothesis tests: transitions, the floor, resampled-day intervals, the information budget
A_ = np.array(R["markov"]["A"])
for r_, a_ in enumerate("ELD"):
    for c, b_ in enumerate("ELD"):
        N[f"tr{a_}{b_}"] = pct(A_[r_, c], 0)
        N[f"lift{a_}{b_}"] = f"{A_[r_, c] / prior[c]:.2f}"
N["testFMarkovZeroOne"], N["testAccMarkovZeroOne"] = (f"{R['test']['markov_01']['macro_f1']:.3f}",
                                                      pct(R["test"]["markov_01"]["acc"]))
BS = R["bootstrap"]
N["nTestDays"] = str(BS["n_days"])
b0 = R["test"]["same_as_last_song"]
N["ciLoPersist"], N["ciHiPersist"] = (f"{x:.3f}" for x in BS["ci"]["same_as_last_song"]["macro_f1"])
for m in MODELS:
    tg, c_, t = TAG[m], BS["ci"][m], R["test"][m]
    N[f"ciLo{tg}"], N[f"ciHi{tg}"] = (f"{x:.3f}" for x in c_["macro_f1"])
    N[f"dF{tg}"] = f"{t['macro_f1'] - b0['macro_f1']:+.3f}"
    N[f"dFLo{tg}"], N[f"dFHi{tg}"] = (f"{x:+.3f}" for x in c_["d_macro_f1"])
    N[f"dLate{tg}"] = f"{t['f1'][1] - b0['f1'][1]:+.2f}"
    N[f"dLateLo{tg}"], N[f"dLateHi{tg}"] = (f"{x:+.2f}" for x in c_["d_late_f1"])
    N[f"dAcc{tg}"] = f"{100 * (t['acc'] - b0['acc']):+.1f}"
    N[f"dAccLo{tg}"], N[f"dAccHi{tg}"] = (f"{100 * x:+.1f}" for x in c_["d_acc"])
    N[f"precLate{tg}"] = pct(t["precision"][1], 0)
N["precLatePersist"] = pct(b0["precision"][1], 0)
N["bitsPrior"] = f"{I['prior_bits']:.2f}"
for key, tg in (("Last outcome", "Last"), ("When", "When"), ("What", "What"), ("How", "How"), ("When+How", "WhenHow"),
                ("All", "All"), ("All over Last outcome", "AllOverLast"),
                ("When+How over Last outcome", "WhenHowOverLast"), ("All over When+How", "AllOverWhenHow")):
    g, (lo, hi) = I["gain"][key], I["gain_ci"][key]
    N[f"bits{tg}"], N[f"bitsLo{tg}"], N[f"bitsHi{tg}"] = f"{g:.3f}", f"{lo:.3f}", f"{hi:.3f}"
    N[f"pctBits{tg}"] = pct(g / I["prior_bits"], 1)
N["pctBitsRest"] = pct(1 - I["gain"]["All"] / I["prior_bits"], 0)
# effective number of equally likely outcomes, 2^(cross-entropy in bits): before anything is known, after my last
# outcome, and after all inputs
N["effPrior"] = f"{2 ** I['prior_bits']:.1f}"
N["effLast"] = f"{2 ** (I['prior_bits'] - I['gain']['Last outcome']):.1f}"
N["effAll"] = f"{2 ** (I['prior_bits'] - I['gain']['All']):.1f}"
N["calIters"] = i(I["iters_all"])
N["corrLink"], N["rTwoDerived"] = f"{L['corr_ridge_vs_derived']:.3f}", f"{L['r2_derived']:.2f}"
N["shareMidDerived"] = pct(L["share_derived_between_0.1_0.9"], 0)
N["gdFinalLoss"] = f"{R['softmax']['loss'][-1]:.3f}"
# decision flips against the floor, the removed input's leak check, and constants the report derives
FL = R["flips"][best_model]
N["flipN"], N["flipShare"] = i(FL["n_flip"]), pct(FL["n_flip"] / FL["n"], 0)
N["flipLateN"], N["flipLateShare"] = i(FL["flip_to"][1]), pct(FL["flip_to"][1] / FL["n_flip"], 0)
N["flipModelRight"], N["flipBaseRight"] = i(FL["model_right"]), i(FL["base_right"])
N["flipNeither"] = i(FL["n_flip"] - FL["model_right"] - FL["base_right"])
for c, nm in enumerate(("Early", "Late", "Done")):
    N[f"flipGain{nm}"], N[f"flipLoss{nm}"] = i(FL["gain_by_class"][c]), i(FL["loss_by_class"][c])
GC = S["removed_gap_input_check"]
N["nAutoStarts"] = i(GC["n_automatic_starts"])
for c, nm in enumerate(("Early", "Late", "Done")):
    N[f"gapLong{nm}"] = pct(GC["share_gap_over_30s"][c], 0)
LK = R["leak_check"]
N["leakBits"], N["leakBitsLo"], N["leakBitsHi"] = (f"{x:.3f}" for x in [LK["gain_bits"]] + LK["gain_ci"])
N["leakF"], N["leakLate"] = f"{LK['macro_f1']['All + gap']:.3f}", f"{LK['late_f1']['All + gap']:.2f}"
N["leakDF"] = f"{LK['macro_f1']['All + gap'] - LK['macro_f1']['All']:+.3f}"
N["leakDLate"] = f"{LK['late_f1']['All + gap'] - LK['late_f1']['All']:+.2f}"
N["ratioLateDone"] = f"{prior[1] / prior[2]:.2f}"
N["ratioDoneLate"] = f"{prior[2] / prior[1]:.1f}"
N["twoD"] = str(2 * S["n_features"])
N["rbfScale"] = f"{B['rbf_svm']['gamma'] * 2 * S['n_features']:.2f}"
N["pcaIndep"] = pct(1 / S["n_features"], 0)
N["logThree"] = f"{np.log(3):.3f}"
N["bitsMax"] = f"{np.log2(3):.2f}"
# cold-read additions: mixture weights and spreads, tau as a share, end-of-song skips, the class-shift term, the floor's
# own train/validation scores, the 27 one-fact rules, a random guesser, the MLP scored in bits, validation R^2
G = S["gmm"]
N["piEarly"], N["piLate"] = pct(G["pi"][0], 0), pct(G["pi"][1], 0)
N["sdEarlySec"] = f"{np.sqrt(G['var'][0]) * S['median_length_s']:.1f}"
N["sdLateSec"] = f"{np.sqrt(G['var'][1]) * S['median_length_s']:.0f}"
N["tauPct"] = pct(S["tau"], 1)
skip_r = d.r[d.y < 2]
N["nEndSkips"], N["nClippedSkips"] = i((skip_r >= 0.975).sum()), i((skip_r >= 1.0).sum())
N["shareEndSkips"] = pct((skip_r >= 0.975).sum() / len(d), 1)
p_te = np.bincount(d.y[d.split == "test"], minlength=3) / (d.split == "test").sum()
N["bitsShift"] = f"{I['prior_bits'] + np.sum(p_te * np.log2(p_te)):.3f}"
N["flipNetN"] = i(FL["model_right"] - FL["base_right"])
BL = R["baselines"]
N["trainFPersist"], N["cvFPersist"], N["cvSDPersist"] = (f"{BL[k]:.3f}" for k in
                                                         ("floor_train_macro_f1", "floor_val_macro_f1", "floor_val_sd"))
rv = BL["one_fact_rules_val_macro_f1"]
ranked = sorted(rv, key=rv.get, reverse=True)
assert ranked[0] == "012", "the floor is no longer the best one-fact rule: rewrite the report's claim"
N["nRules"], N["secondRuleF"] = str(len(rv)), f"{rv[ranked[1]]:.3f}"
N["testFRandom"], N["testAccRandom"] = f"{BL['random_macro_f1']:.3f}", pct(BL["random_acc"])
N["fEarlyRandom"], N["fLateRandom"], N["fDoneRandom"] = (f"{x:.2f}" for x in BL["random_f1"])
MB = R["mlp_bits"]
N["bitsMlp"], N["pctBitsMlp"] = f"{MB['mlp_bits_removed']:.3f}", pct(MB["mlp_bits_removed"] / I["prior_bits"], 1)
N["bitsMlpOverSoftmax"] = f"{MB['mlp_minus_softmax']:+.3f}"
N["bitsLoMlpOverSoftmax"], N["bitsHiMlpOverSoftmax"] = (f"{x:+.3f}" for x in MB["ci"])
N["bitsMlpCap"] = f"{MB['ci'][1]:.3f}"
for m, tg in (("ridge", "Ridge"), ("mlp_reg", "MlpReg")):
    bt = max(reg[m]["cv"], key=lambda r_: r_["mean"])
    N[f"cvRTwo{tg}"], N[f"cvRTwoSD{tg}"] = f"{bt['mean']:.2f}", f"{bt['std']:.2f}"
N["bitsWhenOverHow"] = f"{I['gain']['When+How'] - I['gain']['How']:+.3f}"
N["wImmediateEarly"] = f"{W[fi['start_after_skip'], 0] + W[lags[0], 0]:+.2f}"
# the one-score softmax against the free softmax, and the wrong orders
G = R["gradient"]
N["bitsFree"], N["bitsOneScore"] = (f"{G['test_bits_removed'][k]:.3f}" for k in ("free softmax", "one-score softmax"))
N["valBitsFree"], N["valBitsOneScore"] = (f"{G['val_bits_removed'][k]:.3f}" for k in ("free softmax", "one-score softmax"))
N["pctGradient"] = pct(G["test_bits_removed"]["one-score softmax"] / G["test_bits_removed"]["free softmax"], 0)
N["bitsImpatience"] = f"{G['diff']['free_minus_onescore']:.3f}"
N["bitsImpatienceLo"], N["bitsImpatienceHi"] = (f"{x:.3f}" for x in G["diff_ci"]["free_minus_onescore"])
N["bitsOrderLateEnd"] = f"{G['diff']['natural_minus_late<early<completed']:.2f}"
N["bitsOrderDoneMid"] = f"{G['diff']['natural_minus_early<completed<late']:.2f}"
N["bitsOrderLoMin"] = f"{min(G['diff_ci'][k][0] for k in G['diff_ci'] if k.startswith('natural')):.2f}"
N["pLateFree"], N["pLateOneScore"] = (f"{G['p_late_on_late'][k]:.2f}" for k in ("free softmax", "one-score softmax"))
N["corrGradPC"] = f"{abs(G['corr_onescore_pc1_train']):.2f}"
DO = G["decisions"]
N["testFOneScore"], N["testAccOneScore"] = f"{DO['test']['macro_f1']:.3f}", pct(DO["test"]["acc"])
N["cvFOneScore"] = f"{max(t['mean'] for t in DO['cv']):.3f}"
N["trainFOneScore"] = f"{DO['train_macro_f1']:.3f}"
N["fEarlyOneScore"], N["fLateOneScore"], N["fDoneOneScore"] = (f"{x:.2f}" for x in DO["test"]["f1"])
N["bestOneScoreLam"] = f"{DO['best']['lam']:g}"                      # penalty the one-score softmax's CV picked
N["dFOneVsSoftLo"], N["dFOneVsSoftHi"] = (f"{x:+.3f}" for x in DO["ci"]["d_macro_vs_softmax"])
N["dFOneScoreLo"], N["dFOneScoreHi"] = (f"{x:+.3f}" for x in DO["ci"]["d_macro_vs_floor"])
# information as shares of the uncertainty before anything is known (the report never quotes bare bits)
L0 = I["prior_bits"]
sh = lambda x: pct(x / L0, 1)
ssh = lambda x: f"{100 * x / L0:+.1f}\\%"
for key, tg in (("Last outcome", "Last"), ("When", "When"), ("What", "What"), ("How", "How"), ("When+How", "WhenHow"),
                ("All", "All"), ("All over Last outcome", "AllOverLast"),
                ("When+How over Last outcome", "WhenHowOverLast"), ("All over When+How", "AllOverWhenHow")):
    N[f"pctBitsLo{tg}"], N[f"pctBitsHi{tg}"] = (sh(x) for x in I["gain_ci"][key])
N["pctBitsFree"], N["pctBitsOneScore"] = (sh(G["test_bits_removed"][k]) for k in ("free softmax", "one-score softmax"))
N["pctBitsOrderLateEnd"] = sh(G["order_test_bits_removed"]["late<early<completed"])
N["pctBitsOrderDoneMid"] = sh(G["order_test_bits_removed"]["early<completed<late"])
N["pctBitsRemainder"] = sh(G["diff"]["free_minus_onescore"])
N["pctBitsRemainderLo"], N["pctBitsRemainderHi"] = (sh(x) for x in G["diff_ci"]["free_minus_onescore"])
N["pctGradientVal"] = pct(G["val_bits_removed"]["one-score softmax"] / G["val_bits_removed"]["free softmax"], 0)
N["pctLeak"], N["pctLeakLo"], N["pctLeakHi"] = (sh(x) for x in [LK["gain_bits"]] + LK["gain_ci"])
N["pctMlpOverSoftmax"] = ssh(MB["mlp_minus_softmax"])
N["pctMlpOverSoftmaxLo"], N["pctMlpOverSoftmaxHi"] = (ssh(x) for x in MB["ci"])
N["pctWhenOverHow"] = ssh(I["gain"]["When+How"] - I["gain"]["How"])
N["pctShift"] = sh(I["prior_bits"] + np.sum(p_te * np.log2(p_te)))
os.makedirs(REP, exist_ok=True)
with open(os.path.join(REP, "numbers.tex"), "w") as f:
    f.write("% generated by code/figures.py -- do not edit by hand\n")
    for k, v in N.items():
        if v.startswith("-"):                       # a real minus sign, in text and in math
            v = "\\ensuremath{-}" + v[1:]
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"{len(N)} numbers written to report/numbers.tex; best model by CV: {best_model}")

