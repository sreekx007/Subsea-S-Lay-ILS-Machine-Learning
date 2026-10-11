# Subsea S-Lay ILS surrogate modelling

This project develops machine-learning surrogate models for the plain-pipe
S-Lay finite-element analysis (FEA) model. The first dataset contains pipe and
lay-system inputs together with strain and bending-moment results.

The starter workflow is intentionally small and reproducible. It compares:

- linear regression and ridge regression;
- K-nearest-neighbours (KNN) regression;
- random-forest regression;
- an artificial neural network (ANN) using `MLPRegressor`;
- particle-swarm optimization (PSO) for tuning KNN hyperparameters.

PSO is an optimizer, not a regression algorithm. It searches for model
settings; the tuned KNN model still performs the prediction.

## First surrogate problem

The initial models predict two FEA outputs independently:

- `peak_strain_pct`
- `peak_moment`

They use only five design inputs that are known before an FEA run:

- `R`
- `spacing`
- `OD`
- `t_wall`
- `tension_mt`

This narrow feature set is deliberate. Columns such as `M_SR1`,
`eps_total_SR2_pct`, `yielded_SR3`, convergence statistics, runtime, and
status are produced by or after the simulation. Using them as inputs would
leak the answer into the model and create unrealistically good scores.

By default, training retains completed `status == "ok"` cases and removes
rows flagged `mesh_suspect` or `over_table`. The supplied v4 dataset contains
1,518 rows, including 25 failed cases. The quality filter currently leaves
914 cases for the first benchmark.

## Project layout

```text
data/
  raw/                 Original, unchanged source data
  processed/           Optional derived datasets
models/                 Saved fitted models
notebooks/              Beginner walkthroughs
reports/
  figures/              Evaluation plots
scripts/                 Commands for profiling, training, and PSO
src/subsea_ml/           Reusable Python package
tests/                   Automated checks
```

## Setup on Windows PowerShell

Python 3.11 or 3.12 is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

If PowerShell blocks activation, run the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## Run the study

Create a compact data-quality report:

```powershell
python scripts/profile_data.py
```

Train and compare all baseline models:

```powershell
python scripts/train_baselines.py
```

This writes metrics to `reports/baseline_metrics.csv`, predictions to
`reports/test_predictions.csv`, figures to `reports/figures/`, and fitted
models to `models/`.

Tune KNN for peak strain with the educational PSO implementation:

```powershell
python scripts/optimize_pso.py --target peak_strain_pct
```

For peak moment:

```powershell
python scripts/optimize_pso.py --target peak_moment
```

Run the tests:

```powershell
python -m pytest
```

## How to read the metrics

- **R2**: 1.0 is perfect. Zero is no better than always predicting the test
  mean. Negative values are worse than that simple mean prediction.
- **MAE**: average absolute error in the target's original units.
- **RMSE**: like MAE but penalizes large errors more strongly.
- **NRMSE**: RMSE divided by the test-set target range, which helps compare
  the two differently scaled targets.

### First reproducible run

Using the default quality filter and random 80/20 split (`random_state=42`):

| Target | Best model | Test R2 | Test MAE | Test RMSE |
| --- | --- | ---: | ---: | ---: |
| `peak_strain_pct` | ANN (`MLPRegressor`) | 0.9731 | 0.01063 | 0.02836 |
| `peak_moment` | Random forest | 0.9997 | 31,706.63 | 41,986.12 |

These are interpolation results from one split, not engineering validation.
The full comparison is regenerated in `reports/baseline_metrics.csv`.

The current random 80/20 split is an interpolation benchmark and a learning
starting point. Before engineering use, add harder validation: hold out pipe
sizes, wall-thickness groups, tension levels, or regions of the design space.
That tests whether the surrogate can generalize rather than merely interpolate
near cases it has already seen.

## Recommended study sequence

1. Run `profile_data.py` and review missing, failed, and suspect cases.
2. Run the baseline comparison without changing parameters.
3. Open `notebooks/01_quick_start.ipynb` and work through it cell by cell.
4. Compare test errors and predicted-versus-actual plots.
5. Use PSO to tune KNN, then compare against the untuned KNN result.
6. Add physics-derived pre-FEA features only when their definitions and units
   are confirmed.
7. Introduce design-space holdout tests and uncertainty estimates before the
   surrogate is used for decisions.

## Engineering caution

This repository is a research and learning workflow. A high test R2 alone does
not establish that the surrogate is safe for design. Confirm units, dataset
coverage, FEA convergence, mesh adequacy, extreme cases, and applicable design
code checks with a qualified pipeline engineer.
