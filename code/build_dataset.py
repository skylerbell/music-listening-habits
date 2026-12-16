"""Step 2: clean plays -> labeled examples with features (data/dataset.parquet + data/dataset_summary.json).
Labels come from Spotify's own record of how each play ended, plus one cutoff (tau) that EM learns from my skips.
Features use only what is known when a song starts, in three families: When, How, What."""
import json, os
import numpy as np, pandas as pd
from ml import GMM1D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
WINDOW_START = pd.Timestamp("2025-10-30")      # modeling year (local time); older plays only feed history features
SPLIT = pd.Timestamp("2026-08-20")             # test set = the last ten weeks of the modeling year
SKIP_ENDS = ["fwdbtn", "backbtn", "endplay"]   # next, back, or picked another song: what Spotify flags as skipped
N_LAGS = 10   # each of my last 10 decided plays is its own input, so the models learn how much each one matters
              # instead of me choosing a window (the report's skip-memory panel shows how far back a skip still counts).
# Removed 12/6: "time since the last song". It was computed as (this play's end - its playing time) - the previous end,
# so it also counted any pause during this play, which is not known when the song starts (the check is in main below).
# Its place goes to "was my last decided play a late skip?": with prev1_skip that gives the models my full last outcome,
# exactly what the "same as last song" floor uses.
FEATURES = {
    "When": ["hour_sin", "hour_cos", "dow_sin", "dow_cos"],
    "How": [f"prev{k}_skip" for k in range(1, N_LAGS + 1)]
           + ["prev1_late", "shuffle", "start_after_skip", "start_picked", "start_back", "start_other"],
    "What": ["log_track_plays", "log_artist_plays", "track_past_r", "first_track", "first_artist", "liked"],
}
ALL_FEATURES = sum(FEATURES.values(), [])


def features(p, liked_at, past_r_fill):
    """One row per play, built only from that play's start context and plays that started before it.
    p.y must already hold each decided play's class (early / late / completed), from the learned tau."""
    f = pd.DataFrame(index=p.index)
    # When: clock time as points on a circle, so 23:00 and 00:00 end up close together
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * p.hour / 24), np.cos(2 * np.pi * p.hour / 24)
    f["dow_sin"], f["dow_cos"] = np.sin(2 * np.pi * p.dow / 7), np.cos(2 * np.pi * p.dow / 7)
    # How: was each of my last N_LAGS decided plays a skip? was the last one a late skip? shuffle, how this one started
    decided = p.skip[p.completed | p.skip].astype(float)
    for k in range(1, N_LAGS + 1):
        f[f"prev{k}_skip"] = decided.shift(k).reindex(p.index).ffill().fillna(0.5)
    late = (p.y[p.completed | p.skip] == 1).astype(float)
    f["prev1_late"] = late.shift(1).reindex(p.index).ffill().fillna(0.0)
    f["shuffle"] = p.shuffle.fillna(False).astype(float)
    rs = p.reason_start
    f["start_after_skip"] = (rs == "fwdbtn").astype(float)
    f["start_picked"] = rs.isin(["clickrow", "playbtn"]).astype(float)
    f["start_back"] = (rs == "backbtn").astype(float)
    f["start_other"] = (~rs.isin(["trackdone", "fwdbtn", "clickrow", "playbtn", "backbtn"])).astype(float)
    # What: my history with this song and artist (all years), and whether I had liked it yet
    n_track = p.groupby("track").cumcount()
    n_artist = p.groupby("artist", dropna=False).cumcount()
    f["log_track_plays"], f["log_artist_plays"] = np.log1p(n_track), np.log1p(n_artist)
    earlier_r = p.groupby("track").r.cumsum() - p.r
    f["track_past_r"] = np.where(n_track > 0, earlier_r / n_track.clip(lower=1), past_r_fill)
    f["first_track"], f["first_artist"] = (n_track == 0).astype(float), (n_artist == 0).astype(float)
    liked = pd.to_datetime(p.track.map(liked_at), utc=True)
    f["liked"] = (liked < p.start_utc).astype(float)
    return f[ALL_FEATURES]


if __name__ == "__main__":
    p = pd.read_parquet(os.path.join(DATA, "plays.parquet"))           # every play since 2018, in start order
    p["completed"] = p.reason_end == "trackdone"
    p["skip"] = p.reason_end.isin(SKIP_ENDS)
    T_med = p.drop_duplicates("track").T_ms.median()                    # typical song length, for unknown lengths
    p["r"] = np.where(p.completed, 1.0, np.minimum(p.ms_played / p.T_ms.fillna(T_med), 1.0))
    liked_at = {s["uri"]: s["added_at"] for s in json.load(open(os.path.join(DATA, "api", "saved_tracks.json")))}
    past_r_fill = float(p.r[p.start_local < WINDOW_START].mean())     # first plays of a track get this value

    decided = p.completed | p.skip
    window = (p.start_local >= WINDOW_START) & decided
    train = window & (p.start_local < SPLIT)
    gmm = GMM1D(2).fit(p.r[train & p.skip])                             # tau is learned from training skips only
    tau = gmm.boundary()
    p["y"] = np.select([p.completed, p.r < tau], [2, 0], default=1)     # 0 early skip, 1 late skip, 2 completed
    prev_y = p.y[decided].shift().reindex(p.index)                      # outcome of my previous decided play
    F = features(p, liked_at, past_r_fill)
    assert (F.prev1_skip[window] == (prev_y[window] < 2)).all() and (F.prev1_late[window] == (prev_y[window] == 1)).all()

    # Leakage test: delete every play after a cutoff and rebuild (tau held fixed). Features of earlier plays must not change.
    cut = p.start_local < pd.Timestamp("2026-05-01")
    leak_ok = bool(np.allclose(F[cut].values, features(p[cut], liked_at, past_r_fill).values))
    assert leak_ok, "a feature is looking at later plays"

    # Why "time since the last song" was removed. After an automatic start (the previous song finished and this one
    # began at once), the true gap is zero, so a long computed gap can only be a pause during this play.
    auto = window & (p.reason_start == "trackdone")
    gap_check = {"n_automatic_starts": int(auto.sum()),
                 "share_gap_over_30s": [float((p.gap_prev_s[auto & (p.y == k)] > 30).mean()) for k in range(3)]}

    d = pd.concat([p.loc[window, ["start_utc", "start_local", "track_name", "artist", "reason_end", "T_source",
                                  "skipped"]], F[window]], axis=1)
    d["y"], d["r"], d["prev_y"] = p.y[window], p.r[window], prev_y[window].astype(int)
    d["gap_s"] = p.gap_prev_s[window].clip(lower=0)    # the removed input, kept only to measure what it leaked (not a feature)
    d["split"] = np.where(d.start_local < SPLIT, "train", "test")
    d.reset_index(drop=True).to_parquet(os.path.join(DATA, "dataset.parquet"), index=False)

    inwin = p.start_local >= WINDOW_START
    counts = {s: np.bincount(d.y[d.split == s], minlength=3).tolist() for s in ("train", "test")}
    summary = {
        "window_plays": int(inwin.sum()),
        "dropped_not_a_decision": {k: int(v) for k, v in p.reason_end[inwin & ~decided].value_counts().items()},
        "examples": int(window.sum()), "train": int(train.sum()), "test": int((window & ~train).sum()),
        "n_features": len(ALL_FEATURES),
        "tau": tau, "median_length_s": T_med / 1000, "tau_seconds_at_median_length": tau * T_med / 1000,
        "gmm": {"mu": gmm.mu.tolist(), "var": gmm.var.tolist(), "pi": gmm.pi.tolist(),
                "em_iterations": len(gmm.loglik_), "n_skips": int((train & p.skip).sum())},
        "class_counts": counts,
        "class_share_all": (np.bincount(d.y, minlength=3) / len(d)).round(4).tolist(),
        "length_source": {k: int(v) for k, v in d.T_source.value_counts().items()},
        "agrees_with_spotify_skipped_flag": float(((d.y < 2) == d.skipped.fillna(False).astype(bool)).mean()),
        "liked_share": float(d.liked.mean()), "first_play_share": float(d.first_track.mean()),
        "past_r_fill": past_r_fill, "leakage_test_passed": leak_ok, "removed_gap_input_check": gap_check,
    }
    json.dump(summary, open(os.path.join(DATA, "dataset_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))
