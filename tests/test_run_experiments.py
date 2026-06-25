from pathlib import Path
import sys

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_experiments import build_matchup_df, compute_blend_weights, feat_elo, load_seed_data, parse_submission


def test_parse_submission_splits_stage_id_and_gender():
    sample = pd.DataFrame({"ID": ["2026_1101_1102", "2026_3101_3102"]})
    parsed = parse_submission(sample)

    assert parsed["Season"].tolist() == [2026, 2026]
    assert parsed["Team1ID"].tolist() == [1101, 3101]
    assert parsed["Gender"].tolist() == ["M", "W"]


def test_build_matchup_df_inverts_seed_difference():
    matchups = pd.DataFrame(
        {
            "Season": [2025],
            "Team1ID": [1001],
            "Team2ID": [1002],
        }
    )
    team_features = pd.DataFrame(
        {
            "Season": [2025, 2025],
            "TeamID": [1001, 1002],
            "Elo": [1600.0, 1500.0],
            "SeedNum": [1.0, 8.0],
        }
    )

    matchup_df, feature_cols = build_matchup_df(matchups, team_features, ["Elo", "SeedNum"], use_matchup_interactions=True)

    assert "Diff_Elo" in feature_cols
    assert matchup_df.loc[0, "Diff_Elo"] == 100.0
    assert matchup_df.loc[0, "Diff_SeedNum"] == 7.0
    assert matchup_df.loc[0, "EloSeedInteraction"] == 700.0


def test_build_matchup_df_adds_probability_features():
    matchups = pd.DataFrame(
        {
            "Season": [2025],
            "Team1ID": [1001],
            "Team2ID": [1002],
        }
    )
    team_features = pd.DataFrame(
        {
            "Season": [2025, 2025],
            "TeamID": [1001, 1002],
            "Elo": [1600.0, 1500.0],
            "SeedNum": [1.0, 8.0],
            "NetRating": [12.0, 5.0],
            "PythWR": [0.92, 0.71],
        }
    )

    matchup_df, feature_cols = build_matchup_df(
        matchups,
        team_features,
        ["Elo", "SeedNum", "NetRating", "PythWR"],
        use_matchup_interactions=False,
        use_matchup_probability_features=True,
    )

    assert "EloWinProb" in feature_cols
    assert "SeedWinProb" in feature_cols
    assert matchup_df.loc[0, "EloNetInteraction"] == 700.0
    assert abs(matchup_df.loc[0, "SeedPythInteraction"] - 1.47) < 1e-9
    assert matchup_df.loc[0, "EloWinProb"] > 0.5
    assert matchup_df.loc[0, "SeedWinProb"] > 0.5


def test_compute_blend_weights_sums_to_one():
    y_true = np.array([0, 1, 0, 1])
    preds = {
        "a": np.array([0.2, 0.8, 0.3, 0.7]),
        "b": np.array([0.4, 0.6, 0.45, 0.55]),
    }

    weights = compute_blend_weights(preds, y_true)

    assert set(weights) == {"a", "b"}
    assert abs(sum(weights.values()) - 1.0) < 1e-9
    assert weights["a"] > weights["b"]


def test_feat_elo_returns_mid_and_momentum_columns():
    games = pd.DataFrame(
        {
            "Season": [2025, 2025, 2025],
            "DayNum": [10, 40, 70],
            "WTeamID": [1001, 1002, 1001],
            "LTeamID": [1002, 1001, 1003],
            "WScore": [80, 78, 82],
            "LScore": [70, 74, 65],
            "WLoc": ["H", "N", "A"],
        }
    )

    elo = feat_elo(games)

    assert {"Elo", "EloMid", "EloMomentum"} <= set(elo.columns)
    assert (elo["Elo"] != elo["EloMid"]).any()
    assert np.allclose(elo["EloMomentum"], elo["Elo"] - elo["EloMid"], equal_nan=True)


def test_build_matchup_df_adds_metastack_matchup_features():
    matchups = pd.DataFrame(
        {
            "Season": [2025],
            "Team1ID": [1001],
            "Team2ID": [1002],
        }
    )
    team_features = pd.DataFrame(
        {
            "Season": [2025, 2025],
            "TeamID": [1001, 1002],
            "Elo": [1620.0, 1510.0],
            "TourneyElo": [1600.0, 1490.0],
            "EloMomentum": [15.0, -5.0],
            "SeedNum": [1.0, 8.0],
            "SeedRegion": ["W", "X"],
            "NetRating": [14.0, 5.0],
            "OffRating": [112.0, 104.0],
            "DefRating": [94.0, 99.0],
            "PythWR": [0.93, 0.71],
            "SOSNetRating": [8.0, 3.0],
            "Last10WinRate": [0.9, 0.6],
            "Last10Margin": [12.0, 4.0],
            "Last10NetRating": [15.0, 6.0],
            "Late5WinRate": [1.0, 0.4],
            "Late5Margin": [14.0, 2.0],
            "Late5NetRating": [16.0, 3.0],
            "Late5OffRating": [115.0, 101.0],
            "Late5DefRating": [92.0, 103.0],
            "SeasonMomentum": [4.0, -1.0],
            "AvgHistSeed": [2.0, 7.0],
            "BestHistSeed": [1.0, 5.0],
            "ConfTourneyWinPct": [0.65, 0.48],
            "ConfTourneyMargin": [6.0, 1.5],
            "MasseyMean": [0.92, 0.7],
            "MasseyStd": [0.04, 0.08],
            "MasseyPC1": [1.2, -0.4],
            "MasseyPC2": [0.3, -0.1],
            "MasseyPC3": [0.1, -0.05],
            "AdjNetRatingKP": [13.0, 4.0],
            "ConfNetRatingPctile": [0.95, 0.55],
            "ConfAvgNetRating": [7.0, 2.0],
            "BlowoutRate": [0.5, 0.2],
            "CloseGameWinRate": [0.7, 0.45],
        }
    )
    direct = pd.DataFrame(
        {
            "Season": [2025],
            "Team1ID": [1001],
            "Team2ID": [1002],
            "RegularH2HWinRate": [1.0],
            "RegularH2HMargin": [8.0],
            "RegularH2HPlayed": [1.0],
            "RegularH2HGames": [1.0],
            "SeedMatchupPrior": [0.82],
        }
    )

    matchup_df, feature_cols = build_matchup_df(
        matchups,
        team_features,
        [column for column in team_features.columns if column not in {"Season", "TeamID", "SeedRegion"}],
        use_matchup_interactions=False,
        direct_matchup_features_df=direct,
        use_seed_matchup_prior=True,
        use_absolute_matchup_diffs=True,
        use_metastack_features=True,
    )

    assert "SeedPairSum" in feature_cols
    assert "IDGap" in feature_cols
    assert matchup_df.loc[0, "SeedPairSum"] == 9.0
    assert matchup_df.loc[0, "IDGap"] == 1.0
    assert matchup_df.loc[0, "SameSeedRegion"] == 0.0
    assert matchup_df.loc[0, "RegularH2HWinRate"] == 1.0


def test_build_matchup_df_adds_market_style_probability_features():
    matchups = pd.DataFrame(
        {
            "Season": [2025],
            "Team1ID": [1001],
            "Team2ID": [1002],
        }
    )
    team_features = pd.DataFrame(
        {
            "Season": [2025, 2025],
            "TeamID": [1001, 1002],
            "Elo": [1610.0, 1500.0],
            "TourneyElo": [1590.0, 1490.0],
            "SeedNum": [2.0, 7.0],
            "NetRating": [12.0, 4.0],
            "AdjNetRatingKP": [11.0, 3.0],
            "PythWR": [0.9, 0.74],
            "MasseyMean": [0.91, 0.72],
        }
    )

    matchup_df, feature_cols = build_matchup_df(
        matchups,
        team_features,
        ["Elo", "TourneyElo", "SeedNum", "NetRating", "AdjNetRatingKP", "PythWR", "MasseyMean"],
        use_matchup_interactions=False,
        use_matchup_probability_features=True,
        use_market_style_features=True,
    )

    assert "ConsensusWinProb" in feature_cols
    assert "SignalDisagreement" in feature_cols
    assert matchup_df.loc[0, "ConsensusWinProb"] > 0.5
    assert matchup_df.loc[0, "ConsensusProbGap"] > 0.0


def test_load_seed_data_applies_external_override(tmp_path):
    base = pd.DataFrame(
        {
            "Season": [2025, 2026],
            "Seed": ["W01", "W01"],
            "TeamID": [1001, 1002],
        }
    )
    data_dir = tmp_path
    external_dir = data_dir / "external"
    external_dir.mkdir()
    base.to_csv(data_dir / "MNCAATourneySeeds.csv", index=False)
    pd.DataFrame(
        {
            "Season": [2026],
            "Seed": ["W01"],
            "TeamID": [1999],
        }
    ).to_csv(external_dir / "MNCAATourneySeeds_override.csv", index=False)

    loaded = load_seed_data(data_dir, "MNCAATourneySeeds.csv").sort_values(["Season", "Seed"]).reset_index(drop=True)

    assert loaded["Season"].tolist() == [2025, 2026]
    assert loaded["TeamID"].tolist() == [1001, 1999]
