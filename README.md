# Music Listening Habits

Models my own Spotify listening as a sequence of choices. For each song I play, a softmax model estimates how likely I am to skip it early, skip it late, or finish it, using only what is known when the song starts. After each song, its outcome becomes an input for the next song.

![Inputs available when a song starts](figures/fig1_window.png)

## How it works

- **Outcomes from the raw logs.** Spotify records why each play ended. Finishes and skips come from that field, and a two-component Gaussian mixture, fit with a hand-written EM, splits skips into early and late at about 5.2 s into a typical song.
- **26 inputs per play** from three sources: my history with the song (6), my last ten outcomes (11), and the moment (9: time of day, weekday, shuffle, how the song began). Every input is computed from earlier plays only.
- **One model, several probes.** Softmax regression is the model of the listening state. The other methods each test one property of it, listed below.

## Methods

| Method | What it tests | Implementation | Chosen setting | Searched |
|---|---|---|---|---|
| Gaussian mixture (EM) | where early skips end and late skips begin | `ml.py`, hand-written | crossing of the two components | — |
| Bayes rule on the last outcome | the baseline: "same outcome as last song" | `experiments.py` | — | — |
| Softmax regression | the model of the state | `ml.py`, full-batch gradient descent | λ = 0 | λ ∈ {0, 10⁻⁴, …, 10⁻¹} |
| Linear SVM | whether a different linear classifier does better | scikit-learn `LinearSVC`, hinge loss | C = 0.01 | C ∈ {10⁻³, …, 10} |
| RBF SVM | whether a nonlinear boundary helps | scikit-learn `SVC` | C = 3, γ = 0.001 | C ∈ {0.3, 1, 3, 10}, γ ∈ {0.001, …, 0.03} |
| MLP | whether a nonlinear model helps | scikit-learn `MLPClassifier`, one hidden layer | width 8, α = 0.1 | width ∈ {4, 8, 16, 32}, α ∈ {10⁻⁴, …, 10⁻¹} |
| Ridge regression | predicting the fraction heard directly | `ml.py`, closed form | λ = 1000 | λ ∈ {10, …, 10⁵} |
| MLP regressor | the same, nonlinear | scikit-learn `MLPRegressor` | width 8 | width ∈ {4, 8, 16, 32} |
| One-score softmax | whether one axis, from skipping to finishing, holds the state | `ml.py`, gradient descent | λ = 0.0001 | λ ∈ {0, 10⁻⁴, …, 10⁻¹} |
| PCA | whether that axis appears without any outcomes | `ml.py`, hand-written | — | — |

## Evaluation

The data is split by date. The first 28,322 plays train and tune the models, and the last ten weeks (7,350 plays) are scored once at the end. Tuning uses forward-chaining cross-validation: the training months are cut into five consecutive chunks, and each of four folds fits on the chunks before it and validates on the next. So a model never sees the future, even during tuning. Inputs are standardized on the fitting rows only, and classes are weighted so the rarer late skips count as much as finishes.

Predictions are scored by macro-F1, the mean of the three per-outcome F1 scores. Probabilities are scored separately by cross-entropy, reported as the share of uncertainty each set of inputs removes. Confidence intervals come from resampling the 70 test days.

## Tests

`code/check_ml.py` checks every hand-written algorithm:
- gradients against finite differences
- loss and likelihood never moving the wrong way
- agreement with scikit-learn and SciPy

The latest output is in [`results/check_ml.txt`](results/check_ml.txt), and every check passes. `build_dataset.py` also runs a leakage test: cutting the data at any date leaves every earlier input unchanged.

## Results

Measured on the 7,350 held-out plays:

| | Accuracy | Macro-F1 |
|---|---|---|
| Random guess | 39.0% | 0.332 |
| Same outcome as last song | 65.5% | 0.573 |
| Softmax, all 26 inputs | 60.8% | 0.586 |
| One-score softmax | 65.6% | 0.610 |

The models are trained with class weights so they don't ignore the rarer late skips. Macro-F1 is the target, so a model can beat the baseline there while trailing it on raw accuracy.

- The last outcome carries most of what the inputs know. Skips come in runs.
- One score running from "skipping" to "finishing" holds 94% of the information. PCA finds nearly the same axis without seeing any outcomes (|ρ| = 0.92).
- About 70% of the uncertainty lies outside these inputs. Time of day and model flexibility add nothing detectable.

![Model states and the one-score axis](figures/fig8_onedim.png)

Every score, chosen setting, interval and the final softmax weights are in [`results/results.json`](results/results.json). All eight figures are in [`figures/`](figures).

## Repository layout

All modeling is in Python under `code/`: the hand-written algorithms are in `ml.py`, the inputs and outcomes are built in `build_dataset.py`, and every fit, tuning run and test score comes from `experiments.py`. The MATLAB scripts only draw the figures from what the Python code exports.

```
code/
  build_plays.py      raw export -> one clean row per play
  ml.py               hand-written softmax, one-score softmax, ridge, PCA, Gaussian mixture (EM)
  check_ml.py         tests for ml.py
  build_dataset.py    outcomes, the 26 inputs, leakage test, date split
  experiments.py      cross-validation, final fits, ablations, bootstrap intervals (cached, resumable)
  make_numbers.py     every reported number as LaTeX macros
  export_figdata.py   what each figure plots -> figures/data/
  demo.py             replays a held-out day play by play
  spotify_auth.py, fetch_spotify_api.py   one-time pull of liked-song dates and track lengths
matlab/               one script per figure; make_figures.m draws them all
figures/              the eight figures, and data/ with what each one plots
results/              results.json and the test output
run_all.sh            runs the Python pipeline end to end
```

## Running it

The figures can be redrawn without any listening data, from `figures/data/`:

```bash
matlab -batch "run('matlab/make_figures.m')"
```

The full pipeline needs a Spotify *Extended Streaming History* export (request it in Spotify's privacy settings), placed in the project root:

```bash
pip install -r requirements.txt
./run_all.sh
```

On a 4-core laptop, a full run takes about 12 minutes. `python3 code/demo.py --step` then steps through a held-out day in the terminal. The date split and time zones in the code are set for my own history, so another export will need small edits.

## Data

The listening history itself is not included, since it reveals personal information. The figures and `figures/data/` contain only aggregates and samples of model outputs.
