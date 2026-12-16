#!/usr/bin/env bash
# Rebuild every dataset, check, model and number in the report from the raw Spotify export, and the data behind
# every figure. (data/api/ holds the one-time Spotify Web API pulls made with code/spotify_auth.py +
# code/fetch_spotify_api.py.) The figures themselves are drawn in MATLAB: run matlab/make_figures.m afterwards.
set -euo pipefail
cd "$(dirname "$0")/code"
python3 build_plays.py      # raw export -> data/plays.parquet
python3 check_ml.py         # my hand-written algorithms vs. the math and scikit-learn
python3 build_dataset.py    # labels, features, leakage test, date split -> data/dataset.parquet
python3 experiments.py      # tuning, final fits, ablation, regression -> results/results.json (cached)
python3 make_numbers.py     # every number the report quotes -> report/numbers.tex
python3 export_figdata.py   # what every figure plots -> figures/data/*.csv (then: matlab/make_figures.m)
