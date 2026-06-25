"""Generate goto_conversion submissions from 538 forecasts and backtest all years.

Downloads/uses 538 tournament progression forecasts (2019, 2021-2023) and
goto_conversion probability tables (2024-2025) to produce goto-style H2H
predictions for every tournament year.  Then runs the same model-vs-goto
weight optimisation as backtest_real_goto_blend.py across ALL years combined.

Usage:
    python backtest_538_goto.py                  # run full multi-year backtest
    python backtest_538_goto.py --seasons 2023 2025  # specific years only
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import goto_conversion as gc
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

import run_experiments as rx

# Re-use helpers from the existing scripts
from generate_goto_blend import (
    compute_h2h_matrix,
    load_spelling_map,
    map_team_name,
    is_placeholder_team_name,
)
from backtest_real_goto_blend import (
    build_actual_matchups,
    fit_predict_holdout,
    optimize_goto_clip,
    summarize_components,
    search_two_way,
    search_three_way,
    save_best_rows,
    blend_probs,
    blend_logits,
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 538 → probability table conversion
# ---------------------------------------------------------------------------

def load_538_forecast(csv_path: Path, gender_538: str) -> pd.DataFrame:
    """Load 538 forecast CSV and return pre-tournament probability table.

    Returns a DataFrame indexed by team_name with columns rd1_win … rd7_win
    (same semantics as 538: rd1 = play-in for FF teams, cumulative thereafter).
    Uses the first forecast date — takes ALL teams (results_to=0 for First Four
    teams and results_to=1 for main bracket teams, which is the pre-tournament state).
    """
    df = pd.read_csv(csv_path)
    df = df[df["gender"] == gender_538].copy()

    # Take first forecast date — this is pre-tournament.
    # On this date, main bracket teams have results_to=1 (they "passed" the
    # play-in round by not needing to play it), while First Four teams have
    # results_to=0. Both are valid pre-tournament forecasts.
    first_date = sorted(df["forecast_date"].unique())[0]
    pre = df[df["forecast_date"] == first_date].copy()

    rd_cols = [c for c in pre.columns if c.startswith("rd") and c.endswith("_win")]
    table = pre.set_index("team_name")[rd_cols].copy()
    return table


def prob_table_from_538(forecast_table: pd.DataFrame) -> pd.DataFrame:
    """Convert 538 forecast table to goto-compatible probability table.

    538 has 7 rounds (rd1=play-in through rd7=championship).
    goto tables have 6 rounds (rd1=R64 through rd6=championship).

    For non-First-Four teams, 538 rd1_win == 1.0, so we can use all 7 columns
    directly — compute_h2h_matrix just needs adjacent-round ratios.
    """
    # Keep all rd columns — compute_h2h_matrix handles them
    return forecast_table.copy()


def prob_table_from_goto_csv(csv_path: Path) -> pd.DataFrame:
    """Load a goto probability table CSV (2024/2025 format)."""
    df = pd.read_csv(csv_path, index_col="player")
    if "Elo_Rating" in df.columns:
        df = df.drop("Elo_Rating", axis=1)
    return df


# ---------------------------------------------------------------------------
# H2H predictions for a single gender/season
# ---------------------------------------------------------------------------

def generate_model_predictions_safe(
    inputs: dict[str, pd.DataFrame],
    season: int,
) -> pd.DataFrame:
    """Like backtest_real_goto_blend.generate_model_predictions but handles
    metastack failure gracefully (fills with NaN)."""
    config_lookup = {c.name: c for c in rx.experiment_suite()}

    hybrid_frames = [
        fit_predict_holdout(inputs, config_lookup[rx.BEST_MEN_CONFIG_NAME], "M", season),
        fit_predict_holdout(inputs, config_lookup[rx.BEST_WOMEN_CONFIG_NAME], "W", season),
    ]
    hybrid = pd.concat(hybrid_frames, ignore_index=True).sort_values("ID").reset_index(drop=True)

    try:
        metastack_frames = [
            fit_predict_holdout(inputs, config_lookup["metastack_reference"], "M", season),
            fit_predict_holdout(inputs, config_lookup["metastack_reference"], "W", season),
        ]
        metastack = pd.concat(metastack_frames, ignore_index=True).sort_values("ID").reset_index(drop=True)
        combined = hybrid.rename(columns={"Pred": "Pred_hybrid"}).merge(
            metastack[["ID", "Pred"]].rename(columns={"Pred": "Pred_metastack"}),
            on="ID", how="left", validate="one_to_one",
        )
    except Exception as e:
        log(f"  metastack failed for {season}: {e}")
        combined = hybrid.rename(columns={"Pred": "Pred_hybrid"})
        combined["Pred_metastack"] = np.nan

    return combined


def generate_goto_predictions_for_season(
    prob_table: pd.DataFrame,
    actual_matchups: pd.DataFrame,
    spelling_map: dict[str, int],
) -> pd.DataFrame:
    """Generate goto H2H predictions for actual tournament matchups.

    Returns a DataFrame with columns [ID, Pred_goto_raw].
    """
    # Build name↔ID mappings
    name_to_id: dict[str, int] = {}
    for team_name in prob_table.index:
        tid = map_team_name(team_name, spelling_map)
        if tid is not None:
            name_to_id[team_name] = tid
        elif not is_placeholder_team_name(team_name):
            pass  # silently skip unmapped teams

    id_to_name = {v: k for k, v in name_to_id.items()}

    # Compute full H2H matrix
    h2h = compute_h2h_matrix(prob_table)

    # Look up each actual matchup
    rows = []
    for _, row in actual_matchups.iterrows():
        t1_name = id_to_name.get(int(row["Team1ID"]))
        t2_name = id_to_name.get(int(row["Team2ID"]))

        if t1_name and t2_name and t1_name in h2h and t2_name in h2h.get(t1_name, {}):
            pred = h2h[t1_name][t2_name]
        else:
            pred = np.nan  # flag for missing
        rows.append({"ID": row["ID"], "Pred_goto_raw": pred})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Full multi-year backtest
# ---------------------------------------------------------------------------

def run_multi_year_backtest(
    seasons: list[int],
    data_dir: Path,
    external_dir: Path,
    output_dir: Path,
    step: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs = rx.load_inputs(data_dir)

    all_combined: list[pd.DataFrame] = []

    for season in seasons:
        log(f"--- processing season {season} ---")

        # 1. Generate our model's holdout predictions
        try:
            model_preds = generate_model_predictions_safe(inputs, season)
        except Exception as e:
            log(f"skipping {season}: model predictions failed — {e}")
            continue

        # 2. Generate goto predictions from 538 or goto tables
        goto_frames = []
        for gender, gender_538 in [("M", "mens"), ("W", "womens")]:
            prob_table = None

            # Try 538 first (2019-2023)
            csv_538 = external_dir / "538" / f"fivethirtyeight_ncaa_forecasts_{season}.csv"
            if csv_538.exists():
                forecast = load_538_forecast(csv_538, gender_538)
                prob_table = prob_table_from_538(forecast)
                log(f"  {gender} {season}: loaded 538 forecast ({len(prob_table)} teams)")
            else:
                # Try goto probability table (2024-2025)
                prefix = "mens" if gender == "M" else "womens"
                goto_csv = external_dir / f"{prefix}ProbabilitiesTable{season}.csv"
                if goto_csv.exists():
                    prob_table = prob_table_from_goto_csv(goto_csv)
                    log(f"  {gender} {season}: loaded goto table ({len(prob_table)} teams)")

            if prob_table is None:
                log(f"  {gender} {season}: no probability table found, skipping")
                continue

            # Build actual matchups
            tour = inputs["m_tour"] if gender == "M" else inputs["w_tour"]
            try:
                matchups = build_actual_matchups(tour, season, gender)
            except ValueError:
                log(f"  {gender} {season}: no tournament games found")
                continue

            spelling = load_spelling_map(data_dir, gender)
            goto_preds = generate_goto_predictions_for_season(prob_table, matchups, spelling)
            goto_frames.append(goto_preds)

            mapped = goto_preds["Pred_goto_raw"].notna().sum()
            total = len(goto_preds)
            log(f"  {gender} {season}: mapped {mapped}/{total} matchups")

        if not goto_frames:
            log(f"skipping {season}: no goto predictions generated")
            continue

        goto_df = pd.concat(goto_frames, ignore_index=True)
        combined = model_preds.merge(goto_df, on="ID", how="inner", validate="one_to_one")

        # Drop rows where goto had no mapping
        before = len(combined)
        combined = combined.dropna(subset=["Pred_goto_raw"]).reset_index(drop=True)
        if len(combined) < before:
            log(f"  {season}: dropped {before - len(combined)} rows with missing goto predictions")

        if combined.empty:
            log(f"skipping {season}: no overlapping predictions")
            continue

        combined.insert(0, "Season_holdout", season)
        all_combined.append(combined)
        log(f"  {season}: {len(combined)} total matchups for backtest")

    if not all_combined:
        print("No data to backtest.")
        return

    # Combine all years
    full = pd.concat(all_combined, ignore_index=True)
    log(f"full dataset: {len(full)} matchups across {len(seasons)} seasons")

    # Optimize goto clip on full dataset
    best_clip, clip_table = optimize_goto_clip(full)
    log(f"best goto clip (all years): {best_clip:.3f}")
    full["Pred_goto_best"] = np.clip(full["Pred_goto_raw"].to_numpy(), best_clip, 1.0 - best_clip)

    # Component summary — only include metastack if available
    has_metastack = full["Pred_metastack"].notna().any()
    pred_cols = ["Pred_goto_raw", "Pred_goto_best", "Pred_hybrid"]
    if has_metastack:
        pred_cols.append("Pred_metastack")

    # For weight search, only use rows with all components available
    full_with_meta = full.dropna(subset=["Pred_metastack"]).reset_index(drop=True) if has_metastack else full

    # Component summary — drop NaN rows per component
    comp_rows: list[dict[str, object]] = []
    subsets = {"ALL": full, "M": full[full["Gender"] == "M"], "W": full[full["Gender"] == "W"]}
    for subset_name, subset_df in subsets.items():
        for pred_col in pred_cols:
            valid = subset_df.dropna(subset=[pred_col])
            if len(valid) == 0:
                continue
            y_true = valid["Target"].to_numpy()
            preds = np.clip(valid[pred_col].to_numpy(), 0.001, 0.999)
            comp_rows.append({
                "subset": subset_name,
                "component": pred_col,
                "n_games": len(valid),
                "logloss": float(log_loss(y_true, preds)),
                "brier": float(brier_score_loss(y_true, preds)),
            })
    component_summary = pd.DataFrame(comp_rows).sort_values(["subset", "logloss"]).reset_index(drop=True)

    # Per-season component summary
    per_season_rows = []
    for season in sorted(full["Season_holdout"].unique()):
        sdf = full[full["Season_holdout"] == season]
        for col in pred_cols:
            valid = sdf.dropna(subset=[col])
            if len(valid) == 0:
                continue
            y_true = valid["Target"].to_numpy()
            preds_clipped = np.clip(valid[col].to_numpy(), 0.001, 0.999)
            per_season_rows.append({
                "season": season,
                "component": col,
                "n_games": len(valid),
                "logloss": float(log_loss(y_true, preds_clipped)),
                "brier": float(brier_score_loss(y_true, preds_clipped)),
            })
    per_season = pd.DataFrame(per_season_rows).sort_values(["season", "logloss"]).reset_index(drop=True)

    # Weight optimisation (2-way and 3-way, prob and logit)
    log("running weight search (2-way and 3-way)...")
    two_way_prob_parts = [
        search_two_way(full, "Pred_goto_best", "Pred_hybrid", method="prob_mean", step=step),
    ]
    two_way_logit_parts = [
        search_two_way(full, "Pred_goto_best", "Pred_hybrid", method="logit_mean", step=step),
    ]
    if has_metastack and len(full_with_meta) > 10:
        two_way_prob_parts.append(
            search_two_way(full_with_meta, "Pred_goto_best", "Pred_metastack", method="prob_mean", step=step))
        two_way_logit_parts.append(
            search_two_way(full_with_meta, "Pred_goto_best", "Pred_metastack", method="logit_mean", step=step))

    two_way_prob = pd.concat(two_way_prob_parts, ignore_index=True)
    two_way_logit = pd.concat(two_way_logit_parts, ignore_index=True)

    if has_metastack and len(full_with_meta) > 10:
        three_way_prob = search_three_way(
            full_with_meta, ["Pred_goto_best", "Pred_hybrid", "Pred_metastack"],
            method="prob_mean", step=step,
        )
        three_way_logit = search_three_way(
            full_with_meta, ["Pred_goto_best", "Pred_hybrid", "Pred_metastack"],
            method="logit_mean", step=step,
        )
    else:
        three_way_prob = pd.DataFrame()
        three_way_logit = pd.DataFrame()
    best_summary = save_best_rows(two_way_prob, two_way_logit, three_way_prob, three_way_logit)
    best_summary.insert(0, "seasons", "+".join(str(s) for s in sorted(full["Season_holdout"].unique())))
    best_summary.insert(1, "n_games", len(full))
    best_summary.insert(2, "goto_best_clip", best_clip)

    # Save everything
    full.to_csv(output_dir / "holdout_predictions_multiyear.csv", index=False)
    clip_table.to_csv(output_dir / "goto_clip_search_multiyear.csv", index=False)
    component_summary.to_csv(output_dir / "component_summary_multiyear.csv", index=False)
    per_season.to_csv(output_dir / "component_summary_per_season.csv", index=False)
    two_way_prob.to_csv(output_dir / "two_way_prob_search_multiyear.csv", index=False)
    two_way_logit.to_csv(output_dir / "two_way_logit_search_multiyear.csv", index=False)
    three_way_prob.to_csv(output_dir / "three_way_prob_search_multiyear.csv", index=False)
    three_way_logit.to_csv(output_dir / "three_way_logit_search_multiyear.csv", index=False)
    best_summary.to_csv(output_dir / "best_weight_summary_multiyear.csv", index=False)

    # Print results
    print("\n" + "=" * 80)
    print("MULTI-YEAR GOTO BACKTEST RESULTS")
    print("=" * 80)
    print(f"Seasons: {sorted(full['Season_holdout'].unique())}")
    print(f"Total games: {len(full)}")
    print(f"Best goto clip: {best_clip:.3f}")

    print("\n--- Per-season component logloss ---")
    pivot = per_season.pivot(index="season", columns="component", values="logloss")
    print(pivot.to_string(float_format="%.4f"))

    print("\n--- Overall component summary ---")
    print(component_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n--- Best weight summary ---")
    print(best_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}" if isinstance(x, float) else str(x)))

    print(f"\nArtifacts saved to: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-year goto backtest using 538 + goto probability tables.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--external-dir", default="data/external")
    parser.add_argument("--output-dir", default="artifacts/goto_multiyear_backtest")
    parser.add_argument("--seasons", type=int, nargs="+", default=[2019, 2021, 2022, 2023, 2024, 2025])
    parser.add_argument("--step", type=float, default=0.01, help="Grid step for weight search.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_multi_year_backtest(
        seasons=args.seasons,
        data_dir=Path(args.data_dir),
        external_dir=Path(args.external_dir),
        output_dir=Path(args.output_dir),
        step=args.step,
    )


if __name__ == "__main__":
    main()
