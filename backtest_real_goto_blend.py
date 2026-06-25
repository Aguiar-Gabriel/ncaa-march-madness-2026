from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

import run_experiments as rx


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def build_actual_matchups(tourney_df: pd.DataFrame, season: int, gender: str) -> pd.DataFrame:
    season_df = tourney_df[tourney_df["Season"] == season].copy()
    if season_df.empty:
        raise ValueError(f"No tournament games found for season {season} ({gender}).")

    season_df["Team1ID"] = season_df[["WTeamID", "LTeamID"]].min(axis=1)
    season_df["Team2ID"] = season_df[["WTeamID", "LTeamID"]].max(axis=1)
    season_df["Target"] = (season_df["WTeamID"] == season_df["Team1ID"]).astype(int)
    season_df["Gender"] = gender
    season_df["ID"] = season_df.apply(
        lambda row: f"{int(row['Season'])}_{int(row['Team1ID'])}_{int(row['Team2ID'])}",
        axis=1,
    )
    return season_df[["Season", "Team1ID", "Team2ID", "Target", "Gender", "ID"]].sort_values("ID").reset_index(drop=True)


def build_gender_inputs(
    inputs: dict[str, pd.DataFrame],
    config: rx.ExperimentConfig,
    gender: str,
    season: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], list[str], pd.DataFrame]:
    if gender == "M":
        reg = inputs["m_reg"]
        det = inputs["m_det"]
        tour = inputs["m_tour"]
        seeds = inputs["m_seeds"]
        conf = inputs["m_conf"]
        coaches = inputs["m_coaches"]
        massey = inputs["massey"]
        elo_override = config.elo_k_men
    else:
        reg = inputs["w_reg"]
        det = inputs["w_det"]
        tour = inputs["w_tour"]
        seeds = inputs["w_seeds"]
        conf = inputs["w_conf"]
        coaches = None
        massey = None
        elo_override = config.elo_k_women

    team_feature_cols = rx.get_team_feature_columns(config)
    seasons = sorted(tour["Season"].unique().tolist())

    team_features = rx.build_team_features(
        reg,
        det,
        seeds,
        conf,
        recent_n_games=config.recent_n_games,
        config=config,
        tourney_df=tour,
        coaches_df=coaches,
        massey_df=massey,
        elo_k_override=elo_override,
    )
    direct_matchup_features = rx.build_direct_matchup_features(
        seasons,
        tour,
        seeds,
        include_h2h=config.use_h2h_features,
        include_seed_matchup_prior=config.use_seed_matchup_prior,
        regular_season_games=reg,
        include_regular_h2h=config.use_regular_h2h_features,
    )
    training_df, matchup_feature_cols = rx.build_training_data(
        tour,
        team_features,
        team_feature_cols,
        config.use_matchup_interactions,
        direct_matchup_features_df=direct_matchup_features,
        use_seed_matchup_prior=config.use_seed_matchup_prior,
        use_matchup_probability_features=config.use_matchup_probability_features,
        use_absolute_matchup_diffs=config.use_absolute_matchup_diffs,
        use_metastack_features=config.use_metastack_features,
        use_market_style_features=config.use_market_style_features,
    )
    holdout_df = build_actual_matchups(tour, season=season, gender=gender)
    return team_features, direct_matchup_features, training_df, team_feature_cols, matchup_feature_cols, holdout_df


def fit_predict_holdout(
    inputs: dict[str, pd.DataFrame],
    config: rx.ExperimentConfig,
    gender: str,
    season: int,
) -> pd.DataFrame:
    start = time.perf_counter()
    log(f"building holdout predictions: config={config.name} gender={gender} season={season}")
    (
        team_features,
        direct_matchup_features,
        training_df,
        team_feature_cols,
        matchup_feature_cols,
        holdout_df,
    ) = build_gender_inputs(inputs, config, gender, season)

    train_df = training_df[training_df["Season"] < season].copy()
    if train_df.empty:
        raise ValueError(f"No training rows before season {season} for {config.name} ({gender}).")

    result = rx.evaluate_gender(train_df, matchup_feature_cols, config, gender)
    predictions = rx.predict_matchups(
        holdout_df[["Season", "Team1ID", "Team2ID", "ID"]],
        team_features,
        result,
        team_feature_cols,
        config.use_matchup_interactions,
        direct_matchup_features_df=direct_matchup_features,
        use_seed_matchup_prior=config.use_seed_matchup_prior,
        use_matchup_probability_features=config.use_matchup_probability_features,
        use_absolute_matchup_diffs=config.use_absolute_matchup_diffs,
        use_metastack_features=config.use_metastack_features,
        use_market_style_features=config.use_market_style_features,
    )
    merged = holdout_df.merge(predictions, on="ID", how="left", validate="one_to_one")
    if merged["Pred"].isna().any():
        missing = int(merged["Pred"].isna().sum())
        raise ValueError(f"Missing predictions for {missing} holdout rows in {config.name} ({gender}).")
    elapsed = time.perf_counter() - start
    ll = log_loss(merged["Target"], merged["Pred"])
    log(f"finished holdout predictions: config={config.name} gender={gender} season={season} rows={len(merged)} logloss={ll:.4f} elapsed={elapsed:.1f}s")
    return merged


def generate_model_predictions(inputs: dict[str, pd.DataFrame], season: int) -> pd.DataFrame:
    config_lookup = {config.name: config for config in rx.experiment_suite()}

    hybrid_frames = [
        fit_predict_holdout(inputs, config_lookup[rx.BEST_MEN_CONFIG_NAME], "M", season),
        fit_predict_holdout(inputs, config_lookup[rx.BEST_WOMEN_CONFIG_NAME], "W", season),
    ]
    metastack_frames = [
        fit_predict_holdout(inputs, config_lookup["metastack_reference"], "M", season),
        fit_predict_holdout(inputs, config_lookup["metastack_reference"], "W", season),
    ]

    hybrid = pd.concat(hybrid_frames, ignore_index=True).sort_values("ID").reset_index(drop=True)
    metastack = pd.concat(metastack_frames, ignore_index=True).sort_values("ID").reset_index(drop=True)

    combined = hybrid.rename(columns={"Pred": "Pred_hybrid"}).merge(
        metastack[["ID", "Pred"]].rename(columns={"Pred": "Pred_metastack"}),
        on="ID",
        how="inner",
        validate="one_to_one",
    )
    return combined


def optimize_goto_clip(df: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    rows: list[dict[str, float | str]] = []
    y_true = df["Target"].to_numpy()
    for clip in np.arange(0.005, 0.151, 0.005):
        clipped = np.clip(df["Pred_goto_raw"].to_numpy(), clip, 1.0 - clip)
        rows.append(
            {
                "subset": "ALL",
                "component": "goto",
                "clip": round(float(clip), 3),
                "logloss": float(log_loss(y_true, clipped)),
                "brier": float(brier_score_loss(y_true, clipped)),
            }
        )
    result = pd.DataFrame(rows).sort_values(["logloss", "clip"]).reset_index(drop=True)
    return float(result.iloc[0]["clip"]), result


def summarize_components(df: pd.DataFrame, pred_cols: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    subsets = {"ALL": df, "M": df[df["Gender"] == "M"], "W": df[df["Gender"] == "W"]}
    for subset_name, subset_df in subsets.items():
        y_true = subset_df["Target"].to_numpy()
        for pred_col in pred_cols:
            preds = subset_df[pred_col].to_numpy()
            rows.append(
                {
                    "subset": subset_name,
                    "component": pred_col,
                    "logloss": float(log_loss(y_true, preds)),
                    "brier": float(brier_score_loss(y_true, preds)),
                }
            )
    return pd.DataFrame(rows).sort_values(["subset", "logloss", "component"]).reset_index(drop=True)


def blend_probs(pred_matrix: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return pred_matrix @ weights


def blend_logits(pred_matrix: np.ndarray, weights: np.ndarray) -> np.ndarray:
    logits = np.column_stack([rx.safe_logit(pred_matrix[:, idx]) for idx in range(pred_matrix.shape[1])])
    return rx.clip_probs(rx.safe_sigmoid(logits @ weights))


def search_two_way(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    method: str,
    step: float,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    subsets = {"ALL": df, "M": df[df["Gender"] == "M"], "W": df[df["Gender"] == "W"]}
    weight_grid = np.arange(0.0, 1.0 + 1e-9, step)

    for subset_name, subset_df in subsets.items():
        y_true = subset_df["Target"].to_numpy()
        pred_matrix = subset_df[[col_a, col_b]].to_numpy()
        for weight_a in weight_grid:
            weights = np.array([weight_a, 1.0 - weight_a], dtype="float64")
            if method == "prob_mean":
                blended = blend_probs(pred_matrix, weights)
            elif method == "logit_mean":
                blended = blend_logits(pred_matrix, weights)
            else:
                raise ValueError(f"Unknown method: {method}")
            rows.append(
                {
                    "subset": subset_name,
                    "blend_type": f"{col_a}+{col_b}",
                    "method": method,
                    "w_a": round(float(weight_a), 4),
                    "w_b": round(float(1.0 - weight_a), 4),
                    "logloss": float(log_loss(y_true, blended)),
                    "brier": float(brier_score_loss(y_true, blended)),
                }
            )

    return pd.DataFrame(rows).sort_values(["subset", "logloss", "brier", "w_a"]).reset_index(drop=True)


def search_three_way(df: pd.DataFrame, cols: list[str], method: str, step: float) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    subsets = {"ALL": df, "M": df[df["Gender"] == "M"], "W": df[df["Gender"] == "W"]}
    step_count = int(round(1.0 / step))

    for subset_name, subset_df in subsets.items():
        y_true = subset_df["Target"].to_numpy()
        pred_matrix = subset_df[cols].to_numpy()
        for i in range(step_count + 1):
            for j in range(step_count + 1 - i):
                k = step_count - i - j
                weights = np.array([i, j, k], dtype="float64") / step_count
                if method == "prob_mean":
                    blended = blend_probs(pred_matrix, weights)
                elif method == "logit_mean":
                    blended = blend_logits(pred_matrix, weights)
                else:
                    raise ValueError(f"Unknown method: {method}")
                rows.append(
                    {
                        "subset": subset_name,
                        "blend_type": "+".join(cols),
                        "method": method,
                        "w_goto": round(float(weights[0]), 4),
                        "w_hybrid": round(float(weights[1]), 4),
                        "w_metastack": round(float(weights[2]), 4),
                        "logloss": float(log_loss(y_true, blended)),
                        "brier": float(brier_score_loss(y_true, blended)),
                    }
                )

    return pd.DataFrame(rows).sort_values(
        ["subset", "logloss", "brier", "w_goto", "w_hybrid", "w_metastack"]
    ).reset_index(drop=True)


def save_best_rows(
    two_way_prob: pd.DataFrame,
    two_way_logit: pd.DataFrame,
    three_way_prob: pd.DataFrame,
    three_way_logit: pd.DataFrame,
) -> pd.DataFrame:
    frames = []
    for frame in [two_way_prob, two_way_logit, three_way_prob, three_way_logit]:
        keys = ["subset", "blend_type", "method"]
        frames.append(frame.groupby(keys, as_index=False).first())
    return pd.concat(frames, ignore_index=True).sort_values(["subset", "logloss", "blend_type", "method"]).reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backtest exact 2025 holdout weights for goto + hybrid + metastack.")
    parser.add_argument("--data-dir", default="data", help="Competition data directory.")
    parser.add_argument("--external-dir", default="data/external", help="Directory with goto submissions.")
    parser.add_argument("--output-dir", default="artifacts/goto_real_backtest", help="Directory for output artifacts.")
    parser.add_argument("--season", type=int, default=2025, help="Holdout tournament season to backtest.")
    parser.add_argument("--step", type=float, default=0.01, help="Grid step for weight search.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    external_dir = Path(args.external_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    inputs = rx.load_inputs(data_dir)
    log("starting exact holdout backtest")
    combined = generate_model_predictions(inputs, season=args.season)

    goto_path = external_dir / f"submission{args.season}_goto.csv"
    if not goto_path.exists():
        raise FileNotFoundError(f"goto submission not found: {goto_path}")

    goto_df = pd.read_csv(goto_path).rename(columns={"Pred": "Pred_goto_raw"})
    combined = combined.merge(goto_df, on="ID", how="inner", validate="one_to_one")
    if len(combined) == 0:
        raise ValueError("No overlap between model predictions and goto submission.")

    best_goto_clip, clip_table = optimize_goto_clip(combined)
    log(f"best goto clip on holdout {args.season}: {best_goto_clip:.3f}")
    combined["Pred_goto_best"] = np.clip(combined["Pred_goto_raw"].to_numpy(), best_goto_clip, 1.0 - best_goto_clip)
    combined["Pred_goto_clip_0025"] = np.clip(combined["Pred_goto_raw"].to_numpy(), 0.025, 0.975)

    component_summary = summarize_components(
        combined,
        ["Pred_goto_raw", "Pred_goto_clip_0025", "Pred_goto_best", "Pred_hybrid", "Pred_metastack"],
    )

    two_way_prob = pd.concat(
        [
            search_two_way(combined, "Pred_goto_best", "Pred_hybrid", method="prob_mean", step=args.step),
            search_two_way(combined, "Pred_goto_best", "Pred_metastack", method="prob_mean", step=args.step),
        ],
        ignore_index=True,
    )
    two_way_logit = pd.concat(
        [
            search_two_way(combined, "Pred_goto_best", "Pred_hybrid", method="logit_mean", step=args.step),
            search_two_way(combined, "Pred_goto_best", "Pred_metastack", method="logit_mean", step=args.step),
        ],
        ignore_index=True,
    )
    three_way_prob = search_three_way(
        combined,
        ["Pred_goto_best", "Pred_hybrid", "Pred_metastack"],
        method="prob_mean",
        step=args.step,
    )
    three_way_logit = search_three_way(
        combined,
        ["Pred_goto_best", "Pred_hybrid", "Pred_metastack"],
        method="logit_mean",
        step=args.step,
    )
    best_summary = save_best_rows(two_way_prob, two_way_logit, three_way_prob, three_way_logit)
    best_summary.insert(0, "holdout_season", args.season)
    best_summary.insert(1, "goto_best_clip", best_goto_clip)

    combined.to_csv(output_dir / f"holdout_predictions_{args.season}.csv", index=False)
    clip_table.to_csv(output_dir / f"goto_clip_search_{args.season}.csv", index=False)
    component_summary.to_csv(output_dir / f"component_summary_{args.season}.csv", index=False)
    two_way_prob.to_csv(output_dir / f"two_way_prob_search_{args.season}.csv", index=False)
    two_way_logit.to_csv(output_dir / f"two_way_logit_search_{args.season}.csv", index=False)
    three_way_prob.to_csv(output_dir / f"three_way_prob_search_{args.season}.csv", index=False)
    three_way_logit.to_csv(output_dir / f"three_way_logit_search_{args.season}.csv", index=False)
    best_summary.to_csv(output_dir / f"best_weight_summary_{args.season}.csv", index=False)

    print(f"Holdout season: {args.season}")
    print(f"Rows: {len(combined)}")
    print(f"Best goto clip (overall): {best_goto_clip:.3f}")
    print("\nComponent summary:")
    print(component_summary.to_string(index=False))
    print("\nBest weight summary:")
    print(best_summary.to_string(index=False))
    print(f"\nArtifacts saved to: {output_dir}")


if __name__ == "__main__":
    main()
