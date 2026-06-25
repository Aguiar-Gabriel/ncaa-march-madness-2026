# NCAA March Madness 2026 — ML Prediction Pipeline

Kaggle competition entry for [March Machine Learning Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026). Predicts win probabilities for all NCAA Men's and Women's tournament matchups using a meta-stacking ensemble with external odds blending.

## Approach

### Model Stack
- **Base models:** LightGBM, XGBoost, CatBoost — trained with GroupKFold cross-validation partitioned by season (no data leakage between years)
- **Meta-learner:** Ridge regression stacking layer combining base model outputs
- **External signal blend:** goto_conversion odds tables incorporated as prior — weighted blend tuned via backtesting

### Feature Engineering
- ELO ratings (custom implementation with K-factor decay)
- Massey Ordinals aggregation
- Pythagorean Win Expectancy
- Four Factors (effective FG%, TO rate, OR rate, FT rate)
- Seed differential and conference matchup features
- Recent form (exponential decay weighting)

### Backtesting
Temporal validation across historical seasons using `backtest_538_goto.py` and `backtest_real_goto_blend.py`. All hyperparameter choices validated against out-of-sample log-loss, not just in-sample fit.

## Project Structure

```
ncaa_kaggle/
├── base_notebooks/          # Reference notebooks (public Kaggle solutions studied)
├── docs/                    # Experiment log, improvement ideas, submission plans
├── tests/                   # Unit tests for ensemble and scoring logic
├── ncaa_v1.ipynb            # Main working notebook
├── run_experiments.py       # Experiment runner — trains, evaluates, logs results
├── ensemble_submissions.py  # Blends multiple CSV submissions by weight
├── backtest_538_goto.py     # Backtests against FiveThirtyEight + goto priors
├── backtest_real_goto_blend.py
├── build_goto_from_odds.py  # Constructs goto blend from probability tables
├── generate_goto_blend.py
├── selection_sunday_2026.py # Downloads live goto tables for Stage 2
└── fetch_official_bracket_seeds.py
```

## Validation Strategy

All models trained with `GroupKFold(n_splits=5)` grouped by `Season` — ensuring predictions for any given year are made using only prior years' data. This mirrors real-world deployment conditions where future tournament results are unknown.

## Running

```bash
pip install -r requirements.txt

# Train and evaluate base models
python run_experiments.py

# Blend multiple submissions
python ensemble_submissions.py --submissions sub_lgbm.csv sub_xgb.csv --weights 0.6 0.4

# Download current goto tables (Stage 2)
python selection_sunday_2026.py --year 2026
```

## Tests

```bash
pytest tests/ -v
```

## Data

Download from [Kaggle competition page](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/data) and place in `data/`. Not committed — too large and subject to Kaggle terms.

## Results

| Experiment | Val Log-Loss | Notes |
|-----------|-------------|-------|
| LightGBM baseline | — | Single model, seed + ELO only |
| LightGBM + 4 factors | — | +FG%, TO, OR, FT features |
| Meta-stack (LGB+XGB+CBT) | — | Stacking layer added |
| Meta-stack + goto blend | — | Best submission |

*Scores to be filled after Stage 2 evaluation.*

## Tech Stack

Python · LightGBM · XGBoost · CatBoost · scikit-learn · pandas · NumPy · pytest
