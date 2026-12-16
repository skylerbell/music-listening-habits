"""Demo: replay a stretch of my held-out test months (plays no model was trained on) like a live feed.
Before each song "starts", it shows what the model knew and my softmax regression's three probabilities. Then it
reveals what I actually did, and keeps score against the "same as last song" baseline.

    python3 demo.py                                  # a random day from the test months, first 20 plays
    python3 demo.py --date 2026-10-14 --n 30 --step  # a chosen day; press Enter to reveal each outcome

It uses the exact model in the report (the weights saved in results/results.json). It prints my real song names and
listening times, so it is for running live, never for uploading."""
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from build_dataset import ALL_FEATURES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["early skip", "late skip", "finish"]
COLOR = ["\033[38;2;37;125;224m", "\033[38;2;244;114;48m", "\033[38;2;0;184;148m"]   # one color per outcome
BOLD, RESET = "\033[1m", "\033[0m"

ap = argparse.ArgumentParser(description="Replay held-out plays: the model's odds vs what I actually did.")
ap.add_argument("--date", help="a day in the test months, YYYY-MM-DD (default: a random day with enough plays)")
ap.add_argument("--n", type=int, default=20, help="how many plays to replay (default 20)")
ap.add_argument("--seed", type=int, help="seed for picking the random day")
ap.add_argument("--step", action="store_true", help="wait for Enter before revealing each outcome")
ap.add_argument("--plain", action="store_true", help="no colors")
args = ap.parse_args()
if args.plain:
    COLOR, BOLD, RESET = ["", "", ""], "", ""

d = pd.read_parquet(os.path.join(ROOT, "data", "dataset.parquet"))
R = json.load(open(os.path.join(ROOT, "results", "results.json")))
assert R["features"] == ALL_FEATURES, "results.json was made with other features; rerun ./run_all.sh"
tr, te = d[d.split == "train"], d[d.split == "test"].reset_index(drop=True)

# the softmax from the report, on inputs z-scored with the training months' mean and spread (as in experiments.py)
mu, sd = tr[ALL_FEATURES].values.mean(axis=0), tr[ALL_FEATURES].values.std(axis=0)
sd[sd == 0] = 1
W, b = np.array(R["softmax"]["W"]), np.array(R["softmax"]["b"])
S = ((te[ALL_FEATURES].values - mu) / sd) @ W + b
P = np.exp(S - S.max(axis=1, keepdims=True))
P /= P.sum(axis=1, keepdims=True)
full_f1 = f1_score(te.y, P.argmax(axis=1), average="macro")
assert abs(full_f1 - R["test"]["softmax"]["macro_f1"]) < 1e-9, "these weights don't reproduce the report's score"

days = te.start_local.dt.strftime("%Y-%m-%d")
if args.date:
    rows = te.index[days == args.date]
    if len(rows) == 0:
        raise SystemExit(f"no test plays on {args.date}; the test months run {days.min()} to {days.max()}")
else:
    counts = days.value_counts()
    day = np.random.default_rng(args.seed).choice(sorted(counts.index[counts >= args.n]))
    rows = te.index[days == day]
rows = rows[: args.n]


def how_started(r):
    for flag, text in (("start_after_skip", "started after a skip"), ("start_picked", "I picked it"),
                       ("start_back", "I went back to it"), ("start_other", "other start")):
        if r[flag]:
            return text
    return "after the last song finished"


def mark(ok):
    return "✓" if ok else "✗"


model_right = base_right = 0
for i in rows:
    r = te.loc[i]
    past = " ".join({1.0: "skip", 0.0: "finish"}.get(r[f"prev{k}_skip"], "?") for k in (1, 2, 3))
    plays = int(round(np.expm1(r.log_track_plays)))
    knew = ["shuffle on" if r.shuffle else "shuffle off", how_started(r), f"last 3: {past}",
            "first play" if r.first_track else f"played {plays}x before", "liked" if r.liked else "not liked"]
    p, guess = P[i], int(P[i].argmax())
    print(f"{BOLD}{r.start_local:%a %b %d, %I:%M %p}{RESET}   {str(r.track_name)[:40]} – {str(r.artist)[:28]}")
    print("   knew:   " + " · ".join(knew))
    print("   model:  " + "   ".join(f"{COLOR[c]}{NAMES[c].split()[0]} {p[c]:.2f}{RESET}" for c in range(3))
          + f"   →  {COLOR[guess]}{NAMES[guess]}{RESET}")
    if args.step:
        input("   (Enter to reveal)")
    y, base = int(r.y), int(r.prev_y)
    model_right += guess == y
    base_right += base == y
    heard = "" if y == 2 else f" (heard {r.r:.0%})"
    print(f"   me:     {COLOR[y]}{BOLD}{NAMES[y]}{RESET}{heard}      model {mark(guess == y)}   "
          f"same as last song {mark(base == y)}\n")

print(f"{BOLD}This stretch:{RESET} the model was right on {model_right} of {len(rows)} plays, "
      f"'same as last song' on {base_right}.")
print(f"Whole test period ({len(te):,} plays): macro-F1 {full_f1:.3f} for the model, "
      f"{R['test']['same_as_last_song']['macro_f1']:.3f} for 'same as last song'.")
