from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize as scipy_minimize
from scipy.stats import linregress
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False
from scipy.interpolate import UnivariateSpline
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_SEED = 42
CLIP_LOW = 0.025
CLIP_HIGH = 0.975
MASSEY_SYSTEMS = ["POM", "SAG", "MOR", "DOL", "WLK", "RTH", "COL"]


BASE_TEAM_FEATURES = [
    "WinRate",
    "AvgMargin",
    "AvgPts",
    "AvgOppPts",
    "PythWR",
    "Elo",
    "SOS",
    "RecentWinRate",
    "RecentAvgMargin",
    "FF_eFG",
    "FF_TOVpct",
    "FF_ORBpct",
    "FF_FTR",
    "FF_Opp_eFG",
    "FF_Opp_TOVpct",
    "FF_Opp_ORBpct",
    "FF_Opp_FTR",
    "SeedNum",
    "MasseyMean",
]

ADVANCED_TEAM_FEATURES = [
    "NumGames",
    "MarginStd",
    "CloseGameWinRate",
    "BlowoutRate",
    "OffRating",
    "DefRating",
    "NetRating",
    "Pace",
    "ASTTORatio",
    "TrueShooting",
    "NetRatingStd",
    "RecentOffRating",
    "RecentDefRating",
    "RecentNetRating",
    "RecentPace",
    "FormDeltaWinRate",
    "FormDeltaMargin",
    "FormDeltaNetRating",
    "SeedAvailable",
    "MasseyStd",
    "MasseyBest",
    "MasseyCount",
    "TourneyApps",
    "TourneyWPG",
    "DeepRunRate",
    "TourneySeedAvg",
    "CoachTWR",
]

CONFERENCE_TEAM_FEATURES = [
    "ConfWinRateMean",
    "ConfEloMean",
    "ConfNetRatingMean",
    "ConfPythWRMean",
]

MATCHUP_INTERACTION_FEATURES = [
    "Abs_Diff_Elo",
    "Abs_Diff_SeedNum",
    "Abs_Diff_NetRating",
    "EloSeedInteraction",
    "NetSeedInteraction",
    "FormEloInteraction",
    "PythEloInteraction",
]

MATCHUP_PROBABILITY_FEATURES = [
    "EloWinProb",
    "SeedWinProb",
    "EloNetInteraction",
    "SeedPythInteraction",
]

MARKET_STYLE_TEAM_FEATURES = [
    "TourneyElo",
    "HomeWinRate",
    "AwayWinRate",
    "NeutralWinRate",
    "HomeAvgMargin",
    "AwayAvgMargin",
    "NeutralAvgMargin",
    "TopOppWinRate",
    "TopOppMargin",
]

MARKET_STYLE_MATCHUP_FEATURES = [
    "TourneyEloWinProb",
    "AdjNetWinProb",
    "MasseyWinProb",
    "ConsensusWinProb",
    "SignalDisagreement",
    "ConsensusProbGap",
    "MarketEdgeOverSeed",
    "MarketEdgeOverElo",
]

METASTACK_TEAM_FEATURES = [
    "EloMid",
    "EloMomentum",
    "TourneyElo",
    "SOSNetRating",
    "Last10WinRate",
    "Last10Margin",
    "Last10NetRating",
    "Late5WinRate",
    "Late5Margin",
    "Late5NetRating",
    "Late5OffRating",
    "Late5DefRating",
    "SeasonMomentum",
    "ConfNetRatingPctile",
    "ConfAvgNetRating",
    "AdjOffRatingKP",
    "AdjDefRatingKP",
    "AdjNetRatingKP",
    "AvgHistSeed",
    "BestHistSeed",
    "ConfTourneyWinPct",
    "ConfTourneyMargin",
    "MasseyPC1",
    "MasseyPC2",
    "MasseyPC3",
]

METASTACK_MATCHUP_FEATURES = [
    "Diff_Elo",
    "AbsDiff_Elo",
    "LogEloRatio",
    "Diff_TourneyElo",
    "AbsDiff_TourneyElo",
    "LogTourneyEloRatio",
    "Diff_EloMomentum",
    "AbsDiff_EloMomentum",
    "Diff_SeedNum",
    "SeedPairSum",
    "SeedUpsetFlag",
    "SeedMatchupPrior",
    "SameSeedRegion",
    "EloSeedInteraction",
    "Diff_SeedEloGap",
    "AbsDiff_SeedEloGap",
    "Diff_NetRating",
    "Diff_OffRating",
    "Diff_DefRating",
    "Diff_PythWR",
    "Diff_NetSOSComposite",
    "T1_NetSOSComposite",
    "T2_NetSOSComposite",
    "Diff_FF_eFG",
    "Diff_FF_Opp_eFG",
    "Diff_FF_TOVpct",
    "Diff_FF_ORBpct",
    "Diff_FF_FTR",
    "Diff_WinRate",
    "Diff_AvgMargin",
    "Diff_Last10NetRating",
    "Diff_Last10Margin",
    "Diff_Last10WinRate",
    "FormPowerInteraction",
    "Diff_Late5NetRating",
    "Diff_Late5Margin",
    "Diff_Late5WinRate",
    "Diff_Late5DefAdvantage",
    "Diff_Late5OffRating",
    "Diff_Late5DefRating",
    "Diff_SeasonMomentum",
    "Diff_SOSNetRating",
    "Diff_AvgHistSeed",
    "Diff_BestHistSeed",
    "Diff_ConfTourneyWinPct",
    "Diff_ConfTourneyMargin",
    "Diff_MasseyMean",
    "Diff_MasseyStd",
    "Diff_MasseyPC1",
    "Diff_MasseyPC2",
    "Diff_MasseyPC3",
    "RegularH2HWinRate",
    "RegularH2HMargin",
    "RegularH2HPlayed",
    "RegularH2HGames",
    "Diff_AdjNetRatingKP",
    "AbsDiff_AdjNetRatingKP",
    "Diff_ConfNetRatingPctile",
    "Diff_ConfAvgNetRating",
    "Diff_BlowoutRate",
    "Diff_CloseGameWinRate",
    "IDGap",
]

BEST_MEN_CONFIG_NAME = "advanced_optuna_scipy_sb25"
BEST_WOMEN_CONFIG_NAME = "baseline_scipy_seedblend25"
HYBRID_EXPERIMENT_NAME = "hybrid_m_advanced_optuna_scipy_sb25__w_baseline_scipy_seedblend25"



@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    recent_n_games: int = 10
    n_splits: int = 5
    n_estimators: int = 350
    use_advanced_features: bool = False
    use_conference_features: bool = False
    include_massey_details: bool = False
    use_matchup_interactions: bool = False
    use_hist_gbm: bool = False
    lgb_learning_rate: float = 0.04
    lgb_num_leaves: int = 31
    lgb_min_child_samples: int = 15
    lgb_subsample: float = 0.85
    lgb_colsample_bytree: float = 0.85
    cat_learning_rate: float = 0.04
    cat_depth: int = 6
    lr_c: float = 0.7
    drop_features: tuple[str, ...] = ()
    use_tourney_features: bool = False
    use_h2h_features: bool = False
    use_seed_matchup_prior: bool = False
    use_coach_features: bool = False
    use_matchup_probability_features: bool = False
    use_metastack_features: bool = False
    use_meta_stack: bool = False
    use_extra_trees: bool = False
    use_regular_h2h_features: bool = False
    use_absolute_matchup_diffs: bool = False
    use_market_style_features: bool = False
    use_lgbm_model: bool = True
    use_catboost_model: bool = True
    use_xgb_model: bool = False
    use_extra_trees_regular: bool = False
    xgb_n_estimators: int = 400
    xgb_learning_rate: float = 0.03
    xgb_max_depth: int = 5
    extra_trees_n_estimators: int = 500
    use_logit_blend: bool = False
    recency_decay: float | None = None
    recency_decay_men: float | None = None
    recency_decay_women: float | None = None
    val_seasons: tuple[int, ...] = ()
    pseudo_s2_holdout_seasons: tuple[int, ...] = ()
    use_symmetric_augmentation: bool = False
    use_elo_trend_features: bool = False
    use_ftr_std: bool = False
    use_shadow_selection: bool = False
    use_longshot_correction: bool = False
    longshot_alpha: float = 0.90
    elo_k_men: float | None = None
    elo_k_women: float | None = None
    use_glm_quality: bool = False
    use_spline_calibration: bool = False
    use_xgb_margin_model: bool = False
    xgb_margin_eta: float = 0.0093
    xgb_margin_rounds: int = 704
    xgb_margin_max_depth: int = 4
    use_sos_net_rating: bool = False
    use_recent_four_factors: bool = False
    use_loso: bool = False
    use_margin_regression: bool = False
    margin_lgb_n_estimators: int = 416
    margin_lgb_lr: float = 0.0239
    use_scipy_weights: bool = False
    use_brier_scipy: bool = False
    use_seed_baseline_blend: bool = False
    seed_baseline_weight: float = 0.15
    cat_iterations: int | None = None
    cat_l2_leaf_reg: float = 3.0
    cat_bagging_temperature: float = 1.0
    cat_random_strength: float = 1.0
    use_mixup: bool = False
    mixup_alpha: float = 0.2
    mixup_n_samples: int = 0  # 0 = same as training set size
    use_pyth_residual: bool = False
    use_adj_efficiency: bool = False
    use_massey_individual: bool = False
    massey_top_systems: tuple[str, ...] = ("POM", "SAG")


def clip_probs(values: np.ndarray) -> np.ndarray:
    return np.clip(values, CLIP_LOW, CLIP_HIGH)


def safe_logit(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, 1e-3, 1.0 - 1e-3)
    return np.log(clipped / (1.0 - clipped))


def safe_sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def build_seed_baseline_lookup(tourney_df: pd.DataFrame, seeds_df: pd.DataFrame) -> dict[tuple[int, int], float]:
    """Build historical seed-vs-seed win rate lookup from past tournament games."""
    # Parse seed numbers from raw Seed string (e.g., "W01" -> 1)
    seeds_parsed = seeds_df.copy()
    if "SeedNum" not in seeds_parsed.columns:
        seeds_parsed["SeedNum"] = seeds_parsed["Seed"].str.extract(r"(\d+)").astype(int)
    # Merge seeds to tourney results
    merged = tourney_df.merge(
        seeds_parsed[["Season", "TeamID", "SeedNum"]].rename(columns={"TeamID": "WTeamID", "SeedNum": "WSeed"}),
        on=["Season", "WTeamID"],
        how="left",
    ).merge(
        seeds_parsed[["Season", "TeamID", "SeedNum"]].rename(columns={"TeamID": "LTeamID", "SeedNum": "LSeed"}),
        on=["Season", "LTeamID"],
        how="left",
    )
    merged = merged.dropna(subset=["WSeed", "LSeed"])
    merged["WSeed"] = merged["WSeed"].astype(int)
    merged["LSeed"] = merged["LSeed"].astype(int)

    # Count wins for each seed matchup (lower seed as T1)
    wins: dict[tuple[int, int], list[int]] = {}
    for _, row in merged.iterrows():
        s_lo, s_hi = sorted([row["WSeed"], row["LSeed"]])
        key = (s_lo, s_hi)
        if key not in wins:
            wins[key] = []
        # Did the lower-numbered seed win?
        wins[key].append(1 if row["WSeed"] == s_lo else 0)

    lookup: dict[tuple[int, int], float] = {}
    for key, outcomes in wins.items():
        lookup[key] = sum(outcomes) / len(outcomes) if outcomes else 0.5
    return lookup


def apply_seed_baseline_blend(
    preds: np.ndarray,
    seed1: np.ndarray,
    seed2: np.ndarray,
    seed_lookup: dict[tuple[int, int], float],
    weight: float = 0.15,
) -> np.ndarray:
    """Blend model predictions with historical seed-vs-seed win rates."""
    seed_probs = np.full(len(preds), 0.5)
    for i in range(len(preds)):
        s1, s2 = int(seed1[i]) if not np.isnan(seed1[i]) else 8, int(seed2[i]) if not np.isnan(seed2[i]) else 8
        s_lo, s_hi = sorted([s1, s2])
        hist_prob = seed_lookup.get((s_lo, s_hi), 0.5)
        # If T1 is the lower seed, use hist_prob directly; otherwise flip
        if s1 <= s2:
            seed_probs[i] = hist_prob
        else:
            seed_probs[i] = 1.0 - hist_prob
    blended = (1.0 - weight) * preds + weight * seed_probs
    return clip_probs(blended)


class LogitRidgeMeta:
    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.model = Ridge(alpha=alpha)

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "LogitRidgeMeta":
        self.model.fit(safe_logit(probs), y)
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        return safe_sigmoid(self.model.predict(safe_logit(probs))).astype("float32")


class PlattWrapper:
    def __init__(self, model):
        self.model = model

    def predict(self, values: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(np.asarray(values).reshape(-1, 1))[:, 1]


class IdentityCalibrator:
    def predict(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype="float32")


class SplineCalibrator:
    """Degree-5 spline calibration from 2025 1st-place solution (modeh7).

    Fits a smooth non-parametric mapping from predictions (or margins) to probabilities.
    More flexible than isotonic — can capture empirical asymmetries.
    """

    def __init__(self, k: int = 5, s: float | None = None):
        self.k = k
        self.s = s
        self._spline = None

    def fit(self, preds: np.ndarray, y_true: np.ndarray) -> "SplineCalibrator":
        preds = np.asarray(preds, dtype="float64")
        y_true = np.asarray(y_true, dtype="float64")
        order = np.argsort(preds)
        x_sorted = preds[order]
        y_sorted = y_true[order]
        # Bin into groups for smoother spline fitting
        n_bins = max(20, len(x_sorted) // 30)
        bin_edges = np.linspace(0, len(x_sorted), n_bins + 1, dtype=int)
        x_binned, y_binned = [], []
        for i in range(n_bins):
            sl = slice(bin_edges[i], bin_edges[i + 1])
            if bin_edges[i + 1] > bin_edges[i]:
                x_binned.append(x_sorted[sl].mean())
                y_binned.append(y_sorted[sl].mean())
        x_binned = np.array(x_binned)
        y_binned = np.array(y_binned)
        if len(x_binned) < self.k + 1:
            self._spline = None
            return self
        s_val = self.s if self.s is not None else len(x_binned) * 0.05
        try:
            self._spline = UnivariateSpline(x_binned, y_binned, k=self.k, s=s_val)
        except Exception:
            self._spline = None
        return self

    def predict(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype="float64")
        if self._spline is None:
            return values.astype("float32")
        result = self._spline(values)
        return np.clip(result, 0.01, 0.99).astype("float32")


def load_csv(data_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(data_dir / name)


def load_seed_data(data_dir: Path, name: str) -> pd.DataFrame:
    seeds = load_csv(data_dir, name)
    override_path = data_dir / "external" / name.replace(".csv", "_override.csv")
    if not override_path.exists():
        return seeds

    override = pd.read_csv(override_path)
    override_seasons = set(override["Season"].unique())
    seeds = seeds[~seeds["Season"].isin(override_seasons)]
    return pd.concat([seeds, override], ignore_index=True, sort=False)


def load_inputs(data_dir: Path) -> dict[str, pd.DataFrame]:
    return {
        "m_reg": load_csv(data_dir, "MRegularSeasonCompactResults.csv"),
        "w_reg": load_csv(data_dir, "WRegularSeasonCompactResults.csv"),
        "m_det": load_csv(data_dir, "MRegularSeasonDetailedResults.csv"),
        "w_det": load_csv(data_dir, "WRegularSeasonDetailedResults.csv"),
        "m_tour": load_csv(data_dir, "MNCAATourneyCompactResults.csv"),
        "w_tour": load_csv(data_dir, "WNCAATourneyCompactResults.csv"),
        "m_seeds": load_seed_data(data_dir, "MNCAATourneySeeds.csv"),
        "w_seeds": load_seed_data(data_dir, "WNCAATourneySeeds.csv"),
        "m_conf": load_csv(data_dir, "MTeamConferences.csv"),
        "w_conf": load_csv(data_dir, "WTeamConferences.csv"),
        "m_coaches": load_csv(data_dir, "MTeamCoaches.csv"),
        "massey": load_csv(data_dir, "MMasseyOrdinals.csv"),
        "stage1": load_csv(data_dir, "SampleSubmissionStage1.csv"),
        "stage2": load_csv(data_dir, "SampleSubmissionStage2.csv"),
    }


def normalize_games(df: pd.DataFrame) -> pd.DataFrame:
    winner_view = df.rename(
        columns={
            "WTeamID": "TeamID",
            "LTeamID": "OppID",
            "WScore": "Pts",
            "LScore": "OppPts",
        }
    ).assign(Win=1)
    loser_view = df.rename(
        columns={
            "LTeamID": "TeamID",
            "WTeamID": "OppID",
            "LScore": "Pts",
            "WScore": "OppPts",
        }
    ).assign(Win=0)
    return pd.concat([winner_view, loser_view], ignore_index=True)


def feat_season_stats(games: pd.DataFrame) -> pd.DataFrame:
    games_long = normalize_games(games)
    games_long["Margin"] = games_long["Pts"] - games_long["OppPts"]
    games_long["CloseGame"] = (games_long["Margin"].abs() <= 5).astype(int)
    games_long["CloseWin"] = ((games_long["CloseGame"] == 1) & (games_long["Win"] == 1)).astype(float)
    games_long["BlowoutWin"] = (games_long["Margin"] >= 10).astype(float)
    return (
        games_long.groupby(["Season", "TeamID"])
        .agg(
            WinRate=("Win", "mean"),
            AvgMargin=("Margin", "mean"),
            AvgPts=("Pts", "mean"),
            AvgOppPts=("OppPts", "mean"),
            NumGames=("Win", "count"),
            MarginStd=("Margin", "std"),
            PctCloseGames=("CloseGame", "mean"),
            CloseGameWinRate=("CloseWin", "mean"),
            BlowoutRate=("BlowoutWin", "mean"),
        )
        .reset_index()
    )


def feat_pythagorean(games: pd.DataFrame, exponent: float = 10.25) -> pd.DataFrame:
    games_long = normalize_games(games)
    totals = (
        games_long.groupby(["Season", "TeamID"])
        .agg(TotalPts=("Pts", "sum"), TotalOppPts=("OppPts", "sum"))
        .reset_index()
    )
    totals["PythWR"] = totals["TotalPts"] ** exponent / (
        totals["TotalPts"] ** exponent + totals["TotalOppPts"] ** exponent
    )
    return totals[["Season", "TeamID", "PythWR"]]


def elo_expected(team_rating: float, opp_rating: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((opp_rating - team_rating) / 400.0))


def elo_margin_multiplier(margin: float, cap: float = 25.0) -> float:
    margin = min(abs(float(margin)), cap)
    return float(np.log1p(margin) / np.log1p(cap))


def feat_elo(
    games: pd.DataFrame,
    k: float = 20.0,
    initial: float = 1500.0,
    home_bonus: float = 75.0,
    reversion: float = 0.30,
    margin_cap: float = 25.0,
) -> pd.DataFrame:
    games_sorted = games.sort_values(["Season", "DayNum", "WTeamID", "LTeamID"]).reset_index(drop=True)
    ratings: dict[int, float] = {}
    snapshots: list[dict[str, float]] = []
    # Track per-game Elo for trend/std computation
    season_rating_history: dict[int, list[tuple[int, float]]] = {}

    for season in sorted(games_sorted["Season"].unique()):
        season_games = games_sorted[games_sorted["Season"] == season].copy()
        if season_games.empty:
            continue

        for team_id in list(ratings):
            ratings[team_id] = initial + (ratings[team_id] - initial) * (1.0 - reversion)

        season_teams = sorted(set(season_games["WTeamID"]).union(season_games["LTeamID"]))
        for team_id in season_teams:
            ratings.setdefault(team_id, initial)

        mid_day = float(season_games["DayNum"].median())
        mid_snapshots: dict[int, float] = {}
        season_rating_history.clear()
        for team_id in season_teams:
            season_rating_history[team_id] = []

        game_idx = 0
        for _, row in season_games.iterrows():
            winner = int(row["WTeamID"])
            loser = int(row["LTeamID"])
            winner_rating = ratings[winner]
            loser_rating = ratings[loser]

            winner_adj = winner_rating
            loser_adj = loser_rating
            location = row.get("WLoc", "N")
            if location == "H":
                winner_adj += home_bonus
            elif location == "A":
                loser_adj += home_bonus

            expected_winner = elo_expected(winner_adj, loser_adj)
            k_multiplier = elo_margin_multiplier(row["WScore"] - row["LScore"], cap=margin_cap)
            delta = k * k_multiplier * (1.0 - expected_winner)
            ratings[winner] = winner_rating + delta
            ratings[loser] = loser_rating - delta

            season_rating_history[winner].append((game_idx, ratings[winner]))
            season_rating_history[loser].append((game_idx, ratings[loser]))
            game_idx += 1

            if row["DayNum"] <= mid_day:
                mid_snapshots[winner] = ratings[winner]
                mid_snapshots[loser] = ratings[loser]

        for team_id in season_teams:
            elo_end = ratings[team_id]
            elo_mid = mid_snapshots.get(team_id, elo_end)
            history = season_rating_history[team_id]
            if len(history) >= 3:
                indices = [h[0] for h in history]
                values = [h[1] for h in history]
                slope = linregress(indices, values).slope
                elo_std = float(np.std(values))
            else:
                slope = 0.0
                elo_std = 0.0
            snapshots.append(
                {
                    "Season": season,
                    "TeamID": team_id,
                    "Elo": elo_end,
                    "EloMid": elo_mid,
                    "EloMomentum": elo_end - elo_mid,
                    "EloTrend": slope,
                    "EloStd": elo_std,
                }
            )

    return pd.DataFrame(snapshots)


def feat_glm_quality(games: pd.DataFrame) -> pd.DataFrame:
    """Bradley-Terry GLM quality metric — strength via margin-of-victory regression.

    Fits PointDiff_ij = alpha_i - alpha_j + epsilon per season.
    Each alpha = "points above average" adjusted for opponent strength.
    From 2025 1st-place solution (modeh7).
    """
    snapshots: list[dict] = []
    for season in sorted(games["Season"].unique()):
        sg = games[games["Season"] == season].copy()
        if len(sg) < 20:
            continue
        all_teams = sorted(set(sg["WTeamID"]).union(sg["LTeamID"]))
        team_to_idx = {t: i for i, t in enumerate(all_teams)}
        n_teams = len(all_teams)

        # Build design matrix: row per game, columns = team indicators
        n_games = len(sg)
        x_mat = np.zeros((n_games, n_teams), dtype=np.float32)
        y_vec = np.zeros(n_games, dtype=np.float32)

        for i, (_, row) in enumerate(sg.iterrows()):
            w_idx = team_to_idx[int(row["WTeamID"])]
            l_idx = team_to_idx[int(row["LTeamID"])]
            margin = float(row["WScore"] - row["LScore"])
            x_mat[i, w_idx] = 1.0
            x_mat[i, l_idx] = -1.0
            y_vec[i] = margin

        # Ridge regression (regularized to handle collinearity)
        ridge = Ridge(alpha=1.0, fit_intercept=False)
        ridge.fit(x_mat, y_vec)
        coefficients = ridge.coef_

        for team_id, idx in team_to_idx.items():
            snapshots.append({
                "Season": season,
                "TeamID": team_id,
                "GLMQuality": float(coefficients[idx]),
            })

    return pd.DataFrame(snapshots)


def feat_recent_form(games: pd.DataFrame, recent_n_games: int) -> pd.DataFrame:
    games_long = normalize_games(games).sort_values(["Season", "TeamID", "DayNum"])
    games_long["Margin"] = games_long["Pts"] - games_long["OppPts"]
    recent = (
        games_long.groupby(["Season", "TeamID"])
        .tail(recent_n_games)
        .groupby(["Season", "TeamID"])
        .agg(
            RecentWinRate=("Win", "mean"),
            RecentAvgMargin=("Margin", "mean"),
            RecentAvgPts=("Pts", "mean"),
            RecentAvgOppPts=("OppPts", "mean"),
        )
        .reset_index()
    )
    return recent


def feat_seeds(seeds_df: pd.DataFrame) -> pd.DataFrame:
    parsed = seeds_df.copy()
    parsed["SeedNum"] = parsed["Seed"].str.extract(r"(\d+)").astype(int)
    parsed["SeedRegion"] = parsed["Seed"].str[0]
    parsed["SeedAvailable"] = 1.0
    return parsed[["Season", "TeamID", "SeedNum", "SeedRegion", "SeedAvailable"]]


def feat_massey(
    massey_df: pd.DataFrame,
    include_details: bool,
    systems: list[str] | None = None,
    day_cutoff: int = 133,
    include_individual: bool = False,
    individual_systems: tuple[str, ...] = ("POM", "SAG"),
) -> pd.DataFrame:
    filtered = massey_df.copy()
    if systems:
        filtered = filtered[filtered["SystemName"].isin(systems)]
    filtered = filtered[filtered["RankingDayNum"] <= day_cutoff]
    latest = (
        filtered.sort_values("RankingDayNum")
        .groupby(["Season", "SystemName", "TeamID"])
        .last()
        .reset_index()
    )
    latest["RankPct"] = latest.groupby(["Season", "SystemName"])["OrdinalRank"].transform(
        lambda series: 1.0 - series.rank(pct=True)
    )
    agg = latest.groupby(["Season", "TeamID"]).agg(MasseyMean=("RankPct", "mean")).reset_index()
    if not include_details:
        return agg

    extras = (
        latest.groupby(["Season", "TeamID"])
        .agg(
            MasseyStd=("RankPct", "std"),
            MasseyBest=("RankPct", "max"),
            MasseyCount=("RankPct", "count"),
        )
        .reset_index()
    )
    pivot = latest.pivot_table(index=["Season", "TeamID"], columns="SystemName", values="RankPct")
    pca_rows: list[pd.DataFrame] = []
    for season, season_frame in pivot.groupby(level=0):
        matrix = season_frame.droplevel(0).copy()
        matrix = matrix.fillna(matrix.mean()).fillna(0.5)
        components = pd.DataFrame(
            {
                "Season": season,
                "TeamID": matrix.index.to_numpy(),
                "MasseyPC1": np.zeros(len(matrix), dtype="float32"),
                "MasseyPC2": np.zeros(len(matrix), dtype="float32"),
                "MasseyPC3": np.zeros(len(matrix), dtype="float32"),
            }
        )
        n_components = min(3, matrix.shape[0], matrix.shape[1])
        if n_components >= 1:
            transformed = PCA(n_components=n_components, random_state=RANDOM_SEED).fit_transform(matrix.to_numpy())
            for index in range(n_components):
                components[f"MasseyPC{index + 1}"] = transformed[:, index]
        pca_rows.append(components)

    pca_features = (
        pd.concat(pca_rows, ignore_index=True)
        if pca_rows
        else pd.DataFrame(columns=["Season", "TeamID", "MasseyPC1", "MasseyPC2", "MasseyPC3"])
    )
    result = agg.merge(extras, on=["Season", "TeamID"], how="left").merge(
        pca_features,
        on=["Season", "TeamID"],
        how="left",
    )

    if include_individual:
        for sys_name in individual_systems:
            sys_data = latest[latest["SystemName"] == sys_name][["Season", "TeamID", "RankPct"]].rename(
                columns={"RankPct": f"Massey_{sys_name}"}
            )
            result = result.merge(sys_data, on=["Season", "TeamID"], how="left")

    return result


def build_detailed_team_games(detailed_games: pd.DataFrame) -> pd.DataFrame:
    winner_view = pd.DataFrame(
        {
            "Season": detailed_games["Season"],
            "DayNum": detailed_games["DayNum"],
            "TeamID": detailed_games["WTeamID"],
            "OppID": detailed_games["LTeamID"],
            "Win": 1.0,
            "Pts": detailed_games["WScore"],
            "OppPts": detailed_games["LScore"],
            "FGM": detailed_games["WFGM"],
            "FGA": detailed_games["WFGA"],
            "FGM3": detailed_games["WFGM3"],
            "FTM": detailed_games["WFTM"],
            "FTA": detailed_games["WFTA"],
            "OR": detailed_games["WOR"],
            "DR": detailed_games["WDR"],
            "AST": detailed_games["WAst"],
            "TO": detailed_games["WTO"],
            "Opp_FGM": detailed_games["LFGM"],
            "Opp_FGA": detailed_games["LFGA"],
            "Opp_FGM3": detailed_games["LFGM3"],
            "Opp_FTM": detailed_games["LFTM"],
            "Opp_FTA": detailed_games["LFTA"],
            "Opp_OR": detailed_games["LOR"],
            "Opp_DR": detailed_games["LDR"],
            "Opp_AST": detailed_games["LAst"],
            "Opp_TO": detailed_games["LTO"],
        }
    )
    loser_view = pd.DataFrame(
        {
            "Season": detailed_games["Season"],
            "DayNum": detailed_games["DayNum"],
            "TeamID": detailed_games["LTeamID"],
            "OppID": detailed_games["WTeamID"],
            "Win": 0.0,
            "Pts": detailed_games["LScore"],
            "OppPts": detailed_games["WScore"],
            "FGM": detailed_games["LFGM"],
            "FGA": detailed_games["LFGA"],
            "FGM3": detailed_games["LFGM3"],
            "FTM": detailed_games["LFTM"],
            "FTA": detailed_games["LFTA"],
            "OR": detailed_games["LOR"],
            "DR": detailed_games["LDR"],
            "AST": detailed_games["LAst"],
            "TO": detailed_games["LTO"],
            "Opp_FGM": detailed_games["WFGM"],
            "Opp_FGA": detailed_games["WFGA"],
            "Opp_FGM3": detailed_games["WFGM3"],
            "Opp_FTM": detailed_games["WFTM"],
            "Opp_FTA": detailed_games["WFTA"],
            "Opp_OR": detailed_games["WOR"],
            "Opp_DR": detailed_games["WDR"],
            "Opp_AST": detailed_games["WAst"],
            "Opp_TO": detailed_games["WTO"],
        }
    )
    team_games = pd.concat([winner_view, loser_view], ignore_index=True)
    team_games["Margin"] = team_games["Pts"] - team_games["OppPts"]

    poss = team_games["FGA"] - team_games["OR"] + team_games["TO"] + 0.44 * team_games["FTA"]
    opp_poss = team_games["Opp_FGA"] - team_games["Opp_OR"] + team_games["Opp_TO"] + 0.44 * team_games["Opp_FTA"]
    avg_poss = ((poss + opp_poss) / 2).replace(0, np.nan)

    team_games["eFG"] = (team_games["FGM"] + 0.5 * team_games["FGM3"]) / team_games["FGA"].replace(0, np.nan)
    team_games["TOVpct"] = team_games["TO"] / (team_games["FGA"] + 0.44 * team_games["FTA"] + team_games["TO"]).replace(0, np.nan)
    team_games["ORBpct"] = team_games["OR"] / (team_games["OR"] + team_games["Opp_DR"]).replace(0, np.nan)
    team_games["FTR"] = team_games["FTM"] / team_games["FGA"].replace(0, np.nan)
    team_games["Opp_eFG"] = (team_games["Opp_FGM"] + 0.5 * team_games["Opp_FGM3"]) / team_games["Opp_FGA"].replace(0, np.nan)
    team_games["Opp_TOVpct"] = team_games["Opp_TO"] / (
        team_games["Opp_FGA"] + 0.44 * team_games["Opp_FTA"] + team_games["Opp_TO"]
    ).replace(0, np.nan)
    team_games["Opp_ORBpct"] = team_games["Opp_OR"] / (team_games["Opp_OR"] + team_games["DR"]).replace(0, np.nan)
    team_games["Opp_FTR"] = team_games["Opp_FTM"] / team_games["Opp_FGA"].replace(0, np.nan)
    team_games["OffRating"] = 100.0 * team_games["Pts"] / avg_poss
    team_games["DefRating"] = 100.0 * team_games["OppPts"] / avg_poss
    team_games["NetRating"] = team_games["OffRating"] - team_games["DefRating"]
    team_games["Pace"] = avg_poss
    team_games["ASTTORatio"] = team_games["AST"] / team_games["TO"].replace(0, np.nan)
    team_games["TrueShooting"] = team_games["Pts"] / (
        2.0 * (team_games["FGA"] + 0.44 * team_games["FTA"])
    ).replace(0, np.nan)
    return team_games


def aggregate_detailed_metrics(team_games: pd.DataFrame, prefix: str = "", include_ff: bool = False) -> pd.DataFrame:
    metrics = (
        team_games.groupby(["Season", "TeamID"])
        .agg(
            FF_eFG=("eFG", "mean"),
            FF_TOVpct=("TOVpct", "mean"),
            FF_ORBpct=("ORBpct", "mean"),
            FF_FTR=("FTR", "mean"),
            FF_Opp_eFG=("Opp_eFG", "mean"),
            FF_Opp_TOVpct=("Opp_TOVpct", "mean"),
            FF_Opp_ORBpct=("Opp_ORBpct", "mean"),
            FF_Opp_FTR=("Opp_FTR", "mean"),
            OffRating=("OffRating", "mean"),
            DefRating=("DefRating", "mean"),
            NetRating=("NetRating", "mean"),
            Pace=("Pace", "mean"),
            ASTTORatio=("ASTTORatio", "mean"),
            TrueShooting=("TrueShooting", "mean"),
            NetRatingStd=("NetRating", "std"),
            FTRateStd=("FTR", "std"),
        )
        .reset_index()
    )
    if not prefix:
        return metrics

    ff_cols = ["FF_eFG", "FF_TOVpct", "FF_ORBpct", "FF_FTR",
               "FF_Opp_eFG", "FF_Opp_TOVpct", "FF_Opp_ORBpct", "FF_Opp_FTR"]
    renamed = metrics.rename(
        columns={
            "OffRating": f"{prefix}OffRating",
            "DefRating": f"{prefix}DefRating",
            "NetRating": f"{prefix}NetRating",
            "Pace": f"{prefix}Pace",
            **{col: f"{prefix}{col}" for col in ff_cols},
        }
    )
    keep_cols = ["Season", "TeamID", f"{prefix}OffRating", f"{prefix}DefRating", f"{prefix}NetRating", f"{prefix}Pace"]
    if include_ff:
        keep_cols.extend([f"{prefix}{col}" for col in ff_cols])
    return renamed[keep_cols]


def aggregate_recent_windows(team_games: pd.DataFrame) -> pd.DataFrame:
    ordered = team_games.sort_values(["Season", "TeamID", "DayNum"])
    last10 = (
        ordered.groupby(["Season", "TeamID"])
        .tail(10)
        .groupby(["Season", "TeamID"])
        .agg(
            Last10WinRate=("Win", "mean"),
            Last10Margin=("Margin", "mean"),
            Last10NetRating=("NetRating", "mean"),
        )
        .reset_index()
    )
    late5 = (
        ordered.groupby(["Season", "TeamID"])
        .tail(5)
        .groupby(["Season", "TeamID"])
        .agg(
            Late5WinRate=("Win", "mean"),
            Late5Margin=("Margin", "mean"),
            Late5NetRating=("NetRating", "mean"),
            Late5OffRating=("OffRating", "mean"),
            Late5DefRating=("DefRating", "mean"),
        )
        .reset_index()
    )

    ordered["SeasonHalf"] = ordered.groupby(["Season", "TeamID"])["DayNum"].transform(
        lambda series: np.where(series <= series.median(), "first", "second")
    )
    halves = (
        ordered.groupby(["Season", "TeamID", "SeasonHalf"])["NetRating"]
        .mean()
        .unstack(fill_value=np.nan)
        .reset_index()
        .rename(columns={"first": "FirstHalfNetRating", "second": "SecondHalfNetRating"})
    )
    halves["SeasonMomentum"] = halves["SecondHalfNetRating"] - halves["FirstHalfNetRating"]
    return last10.merge(late5, on=["Season", "TeamID"], how="outer").merge(
        halves[["Season", "TeamID", "SeasonMomentum"]],
        on=["Season", "TeamID"],
        how="left",
    )


def feat_adjusted_efficiency(team_games: pd.DataFrame, iterations: int = 2) -> pd.DataFrame:
    base = (
        team_games.groupby(["Season", "TeamID"])
        .agg(BaseOffRating=("OffRating", "mean"), BaseDefRating=("DefRating", "mean"))
        .reset_index()
    )
    current = base.copy()
    for _ in range(iterations):
        opponent_strength = current.rename(
            columns={
                "TeamID": "OppID",
                "BaseOffRating": "OppOffRating",
                "BaseDefRating": "OppDefRating",
            }
        )
        merged = team_games[["Season", "TeamID", "OppID", "OffRating", "DefRating"]].merge(
            opponent_strength,
            on=["Season", "OppID"],
            how="left",
        )
        league_mean = merged.groupby("Season").agg(
            LeagueOff=("OffRating", "mean"),
            LeagueDef=("DefRating", "mean"),
        )
        merged = merged.merge(league_mean, on="Season", how="left")
        merged["AdjOffGame"] = merged["OffRating"] * merged["LeagueDef"] / merged["OppDefRating"].replace(0, np.nan)
        merged["AdjDefGame"] = merged["DefRating"] * merged["LeagueOff"] / merged["OppOffRating"].replace(0, np.nan)
        current = (
            merged.groupby(["Season", "TeamID"])
            .agg(BaseOffRating=("AdjOffGame", "mean"), BaseDefRating=("AdjDefGame", "mean"))
            .reset_index()
        )

    current = current.rename(
        columns={
            "BaseOffRating": "AdjOffRatingKP",
            "BaseDefRating": "AdjDefRatingKP",
        }
    )
    current["AdjNetRatingKP"] = current["AdjOffRatingKP"] - current["AdjDefRatingKP"]
    return current


def feat_sos_net_rating(games: pd.DataFrame, detailed_metrics: pd.DataFrame) -> pd.DataFrame:
    opponents = normalize_games(games)[["Season", "TeamID", "OppID"]]
    opponent_ratings = detailed_metrics[["Season", "TeamID", "NetRating"]].rename(
        columns={"TeamID": "OppID", "NetRating": "OppNetRating"}
    )
    merged = opponents.merge(opponent_ratings, on=["Season", "OppID"], how="left")
    return (
        merged.groupby(["Season", "TeamID"])["OppNetRating"]
        .mean()
        .reset_index()
        .rename(columns={"OppNetRating": "SOSNetRating"})
    )


def feat_strength_of_schedule(games: pd.DataFrame, elo_df: pd.DataFrame) -> pd.DataFrame:
    opponents = normalize_games(games)[["Season", "TeamID", "OppID"]]
    opponent_elo = elo_df.rename(columns={"TeamID": "OppID", "Elo": "OppElo"})
    merged = opponents.merge(opponent_elo, on=["Season", "OppID"], how="left")
    return (
        merged.groupby(["Season", "TeamID"])["OppElo"]
        .mean()
        .reset_index()
        .rename(columns={"OppElo": "SOS"})
    )


def feat_situational_performance(games: pd.DataFrame, elo_df: pd.DataFrame) -> pd.DataFrame:
    winner_view = pd.DataFrame(
        {
            "Season": games["Season"],
            "DayNum": games["DayNum"],
            "TeamID": games["WTeamID"],
            "OppID": games["LTeamID"],
            "Win": 1.0,
            "Margin": games["WScore"] - games["LScore"],
            "Loc": games["WLoc"].fillna("N"),
        }
    )
    loser_view = pd.DataFrame(
        {
            "Season": games["Season"],
            "DayNum": games["DayNum"],
            "TeamID": games["LTeamID"],
            "OppID": games["WTeamID"],
            "Win": 0.0,
            "Margin": games["LScore"] - games["WScore"],
            "Loc": games["WLoc"].map({"H": "A", "A": "H"}).fillna("N"),
        }
    )
    long_games = pd.concat([winner_view, loser_view], ignore_index=True)
    opponent_elo = elo_df.rename(columns={"TeamID": "OppID", "Elo": "OppElo"})
    long_games = long_games.merge(opponent_elo, on=["Season", "OppID"], how="left")
    long_games["IsHome"] = (long_games["Loc"] == "H").astype(float)
    long_games["IsAway"] = (long_games["Loc"] == "A").astype(float)
    long_games["IsNeutral"] = (long_games["Loc"] == "N").astype(float)
    long_games["HomeWin"] = np.where(long_games["Loc"] == "H", long_games["Win"], np.nan)
    long_games["AwayWin"] = np.where(long_games["Loc"] == "A", long_games["Win"], np.nan)
    long_games["NeutralWin"] = np.where(long_games["Loc"] == "N", long_games["Win"], np.nan)
    long_games["HomeMargin"] = np.where(long_games["Loc"] == "H", long_games["Margin"], np.nan)
    long_games["AwayMargin"] = np.where(long_games["Loc"] == "A", long_games["Margin"], np.nan)
    long_games["NeutralMargin"] = np.where(long_games["Loc"] == "N", long_games["Margin"], np.nan)
    top_threshold = long_games.groupby("Season")["OppElo"].transform(lambda series: series.quantile(0.75))
    long_games["TopOppGame"] = (long_games["OppElo"] >= top_threshold).astype(float)
    long_games["TopOppWin"] = np.where(long_games["TopOppGame"] == 1.0, long_games["Win"], np.nan)
    long_games["TopOppMarginValue"] = np.where(long_games["TopOppGame"] == 1.0, long_games["Margin"], np.nan)

    return (
        long_games.groupby(["Season", "TeamID"])
        .agg(
            HomeWinRate=("HomeWin", "mean"),
            AwayWinRate=("AwayWin", "mean"),
            NeutralWinRate=("NeutralWin", "mean"),
            HomeAvgMargin=("HomeMargin", "mean"),
            AwayAvgMargin=("AwayMargin", "mean"),
            NeutralAvgMargin=("NeutralMargin", "mean"),
            TopOppWinRate=("TopOppWin", "mean"),
            TopOppMargin=("TopOppMarginValue", "mean"),
        )
        .reset_index()
    )


def add_conference_features(team_features: pd.DataFrame, team_conferences: pd.DataFrame) -> pd.DataFrame:
    conference_map = team_conferences[["Season", "TeamID", "ConfAbbrev"]].drop_duplicates()
    enriched = team_features.merge(conference_map, on=["Season", "TeamID"], how="left")
    conference_strength = (
        enriched.groupby(["Season", "ConfAbbrev"])
        .agg(
            ConfWinRateMean=("WinRate", "mean"),
            ConfEloMean=("Elo", "mean"),
            ConfNetRatingMean=("NetRating", "mean"),
            ConfPythWRMean=("PythWR", "mean"),
            ConfAvgNetRating=("NetRating", "mean"),
        )
        .reset_index()
    )
    enriched["ConfNetRatingPctile"] = enriched.groupby(["Season", "ConfAbbrev"])["NetRating"].rank(pct=True)
    enriched = enriched.merge(conference_strength, on=["Season", "ConfAbbrev"], how="left")
    return enriched.drop(columns=["ConfAbbrev"])


def compute_tourney_experience(
    tourney_df: pd.DataFrame,
    seeds_df: pd.DataFrame,
    window: int = 6,
) -> pd.DataFrame:
    wins = (
        tourney_df.groupby(["Season", "WTeamID"])
        .size()
        .reset_index(name="Wins")
        .rename(columns={"WTeamID": "TeamID"})
    )
    apps = seeds_df[["Season", "TeamID", "Seed"]].copy()
    apps["SeedNum"] = apps["Seed"].str.extract(r"(\d+)").astype(int)
    apps = apps.merge(wins, on=["Season", "TeamID"], how="left").fillna({"Wins": 0})
    apps["Wins"] = apps["Wins"].astype(int)
    apps["DeepRun"] = (apps["Wins"] >= 2).astype(int)

    rows: list[dict[str, float]] = []
    seasons = sorted(apps["Season"].unique())
    for season in seasons:
        past = apps[apps["Season"].between(season - window, season - 1)]
        for team_id, group in past.groupby("TeamID"):
            rows.append(
                {
                    "Season": season,
                    "TeamID": int(team_id),
                    "TourneyApps": len(group),
                    "TourneyWPG": group["Wins"].mean(),
                    "DeepRunRate": group["DeepRun"].mean(),
                    "TourneySeedAvg": group["SeedNum"].mean(),
                    "AvgHistSeed": group["SeedNum"].mean(),
                    "BestHistSeed": group["SeedNum"].min(),
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=[
                "Season",
                "TeamID",
                "TourneyApps",
                "TourneyWPG",
                "DeepRunRate",
                "TourneySeedAvg",
                "AvgHistSeed",
                "BestHistSeed",
            ]
        )
    return pd.DataFrame(rows)


def feat_tourney_elo_snapshot(
    tourney_df: pd.DataFrame,
    k: float = 32.0,
    initial: float = 1500.0,
    reversion: float = 0.15,
    margin_cap: float = 20.0,
) -> pd.DataFrame:
    ratings: dict[int, float] = {}
    rows: list[dict[str, float]] = []
    for season in sorted(tourney_df["Season"].unique()):
        season_games = tourney_df[tourney_df["Season"] == season].sort_values(["DayNum", "WTeamID", "LTeamID"])
        if season_games.empty:
            continue
        for team_id in list(ratings):
            ratings[team_id] = initial + (ratings[team_id] - initial) * (1.0 - reversion)

        season_teams = sorted(set(season_games["WTeamID"]).union(season_games["LTeamID"]))
        for team_id in season_teams:
            ratings.setdefault(team_id, initial)

        for _, row in season_games.iterrows():
            winner = int(row["WTeamID"])
            loser = int(row["LTeamID"])
            expected = elo_expected(ratings[winner], ratings[loser])
            delta = k * elo_margin_multiplier(row["WScore"] - row["LScore"], cap=margin_cap) * (1.0 - expected)
            ratings[winner] += delta
            ratings[loser] -= delta

        next_season = season + 1
        for team_id in season_teams:
            rows.append({"Season": next_season, "TeamID": team_id, "TourneyElo": ratings[team_id]})

    return pd.DataFrame(rows)


def compute_conference_tourney_history(
    team_conferences: pd.DataFrame,
    tourney_df: pd.DataFrame,
    window: int = 5,
) -> pd.DataFrame:
    conference_map = team_conferences[["Season", "TeamID", "ConfAbbrev"]].drop_duplicates()
    games = (
        tourney_df[["Season", "WTeamID", "LTeamID", "WScore", "LScore"]]
        .merge(
            conference_map.rename(columns={"TeamID": "WTeamID", "ConfAbbrev": "WConf"}),
            on=["Season", "WTeamID"],
            how="left",
        )
        .merge(
            conference_map.rename(columns={"TeamID": "LTeamID", "ConfAbbrev": "LConf"}),
            on=["Season", "LTeamID"],
            how="left",
        )
    )
    if games.empty:
        return pd.DataFrame(columns=["Season", "ConfAbbrev", "ConfTourneyWinPct", "ConfTourneyMargin"])

    conf_rows = pd.concat(
        [
            games[["Season", "WConf", "WScore", "LScore"]].rename(
                columns={"WConf": "ConfAbbrev", "WScore": "Pts", "LScore": "OppPts"}
            ).assign(Win=1.0),
            games[["Season", "LConf", "LScore", "WScore"]].rename(
                columns={"LConf": "ConfAbbrev", "LScore": "Pts", "WScore": "OppPts"}
            ).assign(Win=0.0),
        ],
        ignore_index=True,
    ).dropna(subset=["ConfAbbrev"])
    conf_rows["Margin"] = conf_rows["Pts"] - conf_rows["OppPts"]
    season_conf = (
        conf_rows.groupby(["Season", "ConfAbbrev"])
        .agg(SeasonWinPct=("Win", "mean"), SeasonMargin=("Margin", "mean"))
        .reset_index()
    )

    rows: list[dict[str, float]] = []
    for season in sorted(season_conf["Season"].unique()):
        past = season_conf[season_conf["Season"].between(season - window, season - 1)]
        for conf_abbrev, group in past.groupby("ConfAbbrev"):
            rows.append(
                {
                    "Season": season,
                    "ConfAbbrev": conf_abbrev,
                    "ConfTourneyWinPct": group["SeasonWinPct"].mean(),
                    "ConfTourneyMargin": group["SeasonMargin"].mean(),
                }
            )

    return pd.DataFrame(rows)


def compute_coach_tourney_records(
    coaches_df: pd.DataFrame,
    tourney_df: pd.DataFrame,
) -> pd.DataFrame:
    active = coaches_df[coaches_df["LastDayNum"] >= 132].copy()
    coach_season = active[["Season", "TeamID", "CoachName"]].drop_duplicates(subset=["Season", "TeamID"])
    if coach_season.empty:
        return pd.DataFrame(columns=["Season", "TeamID", "CoachTWR"])

    win_rows = tourney_df[["Season", "WTeamID"]].copy().rename(columns={"WTeamID": "TeamID"})
    win_rows["CoachWin"] = 1
    loss_rows = tourney_df[["Season", "LTeamID"]].copy().rename(columns={"LTeamID": "TeamID"})
    loss_rows["CoachLoss"] = 1

    wins = coach_season.merge(win_rows, on=["Season", "TeamID"], how="left").fillna({"CoachWin": 0})
    losses = coach_season.merge(loss_rows, on=["Season", "TeamID"], how="left").fillna({"CoachLoss": 0})
    season_wins = wins.groupby(["Season", "CoachName"])["CoachWin"].sum().reset_index()
    season_losses = losses.groupby(["Season", "CoachName"])["CoachLoss"].sum().reset_index()
    season_results = (
        season_wins.merge(season_losses, on=["Season", "CoachName"], how="outer")
        .fillna(0)
        .sort_values(["CoachName", "Season"])
    )

    season_results["PriorWins"] = season_results.groupby("CoachName")["CoachWin"].cumsum() - season_results["CoachWin"]
    season_results["PriorLosses"] = (
        season_results.groupby("CoachName")["CoachLoss"].cumsum() - season_results["CoachLoss"]
    )
    season_results["CoachTWR"] = (
        (season_results["PriorWins"] + 1.0) / (season_results["PriorWins"] + season_results["PriorLosses"] + 2.0)
    )
    return coach_season.merge(
        season_results[["Season", "CoachName", "CoachTWR"]],
        on=["Season", "CoachName"],
        how="left",
    )[["Season", "TeamID", "CoachTWR"]]


def compute_h2h_by_season(
    tourney_df: pd.DataFrame,
    seasons: list[int],
    prior_n: int = 3,
) -> pd.DataFrame:
    canonical = tourney_df[["Season", "WTeamID", "LTeamID"]].copy()
    canonical["Team1ID"] = canonical[["WTeamID", "LTeamID"]].min(axis=1)
    canonical["Team2ID"] = canonical[["WTeamID", "LTeamID"]].max(axis=1)
    canonical["Team1Win"] = (canonical["WTeamID"] == canonical["Team1ID"]).astype(float)
    canonical = canonical.sort_values("Season")

    summary = (
        canonical.groupby(["Season", "Team1ID", "Team2ID"])["Team1Win"]
        .agg(["sum", "count"])
        .reset_index()
        .rename(columns={"sum": "Wins", "count": "Games"})
    )

    cumulative: dict[tuple[int, int], tuple[float, int]] = {}
    rows: list[dict[str, float]] = []
    for season in sorted(seasons):
        for (team1_id, team2_id), (wins, games) in cumulative.items():
            rows.append(
                {
                    "Season": season,
                    "Team1ID": team1_id,
                    "Team2ID": team2_id,
                    "H2H_WinRate": (wins + prior_n * 0.5) / (games + prior_n),
                    "H2H_Games": min(games, 5),
                }
            )
        season_games = summary[summary["Season"] == season]
        for _, row in season_games.iterrows():
            key = (int(row["Team1ID"]), int(row["Team2ID"]))
            prev_wins, prev_games = cumulative.get(key, (0.0, 0))
            cumulative[key] = (prev_wins + float(row["Wins"]), prev_games + int(row["Games"]))

    if not rows:
        return pd.DataFrame(columns=["Season", "Team1ID", "Team2ID", "H2H_WinRate", "H2H_Games"])
    return pd.DataFrame(rows)


def compute_regular_h2h_features(games: pd.DataFrame) -> pd.DataFrame:
    canonical = games[["Season", "WTeamID", "LTeamID", "WScore", "LScore"]].copy()
    canonical["Team1ID"] = canonical[["WTeamID", "LTeamID"]].min(axis=1)
    canonical["Team2ID"] = canonical[["WTeamID", "LTeamID"]].max(axis=1)
    canonical["Team1Win"] = (canonical["WTeamID"] == canonical["Team1ID"]).astype(float)
    canonical["Team1Margin"] = np.where(
        canonical["WTeamID"] == canonical["Team1ID"],
        canonical["WScore"] - canonical["LScore"],
        canonical["LScore"] - canonical["WScore"],
    )
    regular_h2h = (
        canonical.groupby(["Season", "Team1ID", "Team2ID"])
        .agg(
            RegularH2HWinRate=("Team1Win", "mean"),
            RegularH2HMargin=("Team1Margin", "mean"),
            RegularH2HGames=("Team1Win", "count"),
        )
        .reset_index()
    )
    regular_h2h["RegularH2HPlayed"] = (regular_h2h["RegularH2HGames"] > 0).astype(float)
    return regular_h2h


def compute_seed_matchup_prior_by_season(
    tourney_df: pd.DataFrame,
    seeds_df: pd.DataFrame,
    seasons: list[int],
    prior_n: int = 2,
    prior_rate: float = 0.65,
) -> pd.DataFrame:
    seeded_games = (
        tourney_df.merge(
            seeds_df[["Season", "TeamID", "Seed"]].rename(columns={"TeamID": "WTeamID", "Seed": "WSeed"}),
            on=["Season", "WTeamID"],
            how="left",
        )
        .merge(
            seeds_df[["Season", "TeamID", "Seed"]].rename(columns={"TeamID": "LTeamID", "Seed": "LSeed"}),
            on=["Season", "LTeamID"],
            how="left",
        )
        .dropna(subset=["WSeed", "LSeed"])
    )
    seeded_games["WSeedNum"] = seeded_games["WSeed"].str.extract(r"(\d+)").astype(int)
    seeded_games["LSeedNum"] = seeded_games["LSeed"].str.extract(r"(\d+)").astype(int)
    seeded_games["Seed1"] = seeded_games[["WSeedNum", "LSeedNum"]].min(axis=1)
    seeded_games["Seed2"] = seeded_games[["WSeedNum", "LSeedNum"]].max(axis=1)
    seeded_games["LowerSeedWin"] = (seeded_games["WSeedNum"] <= seeded_games["LSeedNum"]).astype(float)

    summary = (
        seeded_games.groupby(["Season", "Seed1", "Seed2"])["LowerSeedWin"]
        .agg(["sum", "count"])
        .reset_index()
        .rename(columns={"sum": "Wins", "count": "Games"})
    )

    cumulative: dict[tuple[int, int], tuple[float, int]] = {}
    rows: list[dict[str, float]] = []
    for season in sorted(seasons):
        for (seed1, seed2), (wins, games) in cumulative.items():
            rows.append(
                {
                    "Season": season,
                    "Seed1": seed1,
                    "Seed2": seed2,
                    "SeedMatchupPrior": (wins + prior_n * prior_rate) / (games + prior_n),
                }
            )
        season_games = summary[summary["Season"] == season]
        for _, row in season_games.iterrows():
            key = (int(row["Seed1"]), int(row["Seed2"]))
            prev_wins, prev_games = cumulative.get(key, (0.0, 0))
            cumulative[key] = (prev_wins + float(row["Wins"]), prev_games + int(row["Games"]))

    if not rows:
        return pd.DataFrame(columns=["Season", "Seed1", "Seed2", "SeedMatchupPrior"])
    return pd.DataFrame(rows)


def get_team_feature_columns(config: ExperimentConfig) -> list[str]:
    feature_cols = list(BASE_TEAM_FEATURES)
    if config.use_advanced_features:
        feature_cols.extend(ADVANCED_TEAM_FEATURES)
    if config.use_conference_features:
        feature_cols.extend(CONFERENCE_TEAM_FEATURES)
    if config.use_market_style_features:
        feature_cols.extend(MARKET_STYLE_TEAM_FEATURES)
    if config.use_tourney_features:
        feature_cols.extend(
            ["TourneyApps", "TourneyWPG", "DeepRunRate", "TourneySeedAvg", "AvgHistSeed", "BestHistSeed"]
        )
    if config.use_coach_features:
        feature_cols.append("CoachTWR")
    if config.use_metastack_features:
        feature_cols.extend(METASTACK_TEAM_FEATURES)
    if config.use_elo_trend_features:
        feature_cols.extend(["EloTrend", "EloStd"])
    if config.use_ftr_std:
        feature_cols.append("FTRateStd")
    if config.use_glm_quality:
        feature_cols.append("GLMQuality")
    if config.use_sos_net_rating:
        feature_cols.append("SOSNetRating")
    if config.use_recent_four_factors:
        feature_cols.extend([
            "RecentFF_eFG", "RecentFF_TOVpct", "RecentFF_ORBpct", "RecentFF_FTR",
            "RecentFF_Opp_eFG", "RecentFF_Opp_TOVpct", "RecentFF_Opp_ORBpct", "RecentFF_Opp_FTR",
        ])
    if config.use_pyth_residual:
        feature_cols.append("PythResidual")
    if config.use_adj_efficiency:
        feature_cols.extend(["AdjOffRatingKP", "AdjDefRatingKP", "AdjNetRatingKP"])
    if config.use_massey_individual:
        feature_cols.extend([f"Massey_{sys}" for sys in config.massey_top_systems])
    return list(dict.fromkeys(feature_cols))


def build_team_features(
    games: pd.DataFrame,
    detailed_games: pd.DataFrame,
    seeds_df: pd.DataFrame,
    team_conferences: pd.DataFrame,
    recent_n_games: int,
    config: ExperimentConfig,
    tourney_df: pd.DataFrame | None = None,
    coaches_df: pd.DataFrame | None = None,
    massey_df: pd.DataFrame | None = None,
    elo_k_override: float | None = None,
) -> pd.DataFrame:
    team_features = feat_season_stats(games)
    pyth = feat_pythagorean(games)
    elo_kwargs = {}
    if elo_k_override is not None:
        elo_kwargs["k"] = elo_k_override
    elo = feat_elo(games, **elo_kwargs)
    recent_basic = feat_recent_form(games, recent_n_games=recent_n_games)
    detailed_team_games = build_detailed_team_games(detailed_games)
    detailed_metrics = aggregate_detailed_metrics(detailed_team_games)
    advanced_recent = aggregate_recent_windows(detailed_team_games)
    recent_detailed = aggregate_detailed_metrics(
        detailed_team_games.sort_values(["Season", "TeamID", "DayNum"]).groupby(["Season", "TeamID"]).tail(recent_n_games),
        prefix="Recent",
        include_ff=config.use_recent_four_factors,
    )
    sos = feat_strength_of_schedule(games, elo)
    situational = feat_situational_performance(games, elo) if config.use_market_style_features else pd.DataFrame()
    sos_net = feat_sos_net_rating(games, detailed_metrics)
    adj_eff = feat_adjusted_efficiency(detailed_team_games) if (config.use_metastack_features or config.use_adj_efficiency) else pd.DataFrame()
    seeds = feat_seeds(seeds_df)

    team_features = team_features.merge(pyth, on=["Season", "TeamID"], how="left")
    team_features = team_features.merge(elo, on=["Season", "TeamID"], how="left")
    team_features = team_features.merge(recent_basic, on=["Season", "TeamID"], how="left")
    team_features = team_features.merge(detailed_metrics, on=["Season", "TeamID"], how="left")
    team_features = team_features.merge(advanced_recent, on=["Season", "TeamID"], how="left")
    team_features = team_features.merge(recent_detailed, on=["Season", "TeamID"], how="left")
    team_features = team_features.merge(sos, on=["Season", "TeamID"], how="left")
    if not situational.empty:
        team_features = team_features.merge(situational, on=["Season", "TeamID"], how="left")
    team_features = team_features.merge(sos_net, on=["Season", "TeamID"], how="left")
    if not adj_eff.empty:
        team_features = team_features.merge(adj_eff, on=["Season", "TeamID"], how="left")
    team_features = team_features.merge(seeds, on=["Season", "TeamID"], how="left")

    if config.use_glm_quality:
        glm = feat_glm_quality(games)
        team_features = team_features.merge(glm, on=["Season", "TeamID"], how="left")
        team_features["GLMQuality"] = team_features["GLMQuality"].fillna(0.0)

    if massey_df is not None:
        massey_features = feat_massey(
            massey_df,
            include_details=config.include_massey_details,
            systems=MASSEY_SYSTEMS,
            include_individual=config.use_massey_individual,
            individual_systems=config.massey_top_systems,
        )
        team_features = team_features.merge(massey_features, on=["Season", "TeamID"], how="left")
        if config.use_massey_individual:
            for sys_name in config.massey_top_systems:
                col = f"Massey_{sys_name}"
                if col in team_features.columns:
                    team_features[col] = team_features[col].fillna(team_features["MasseyMean"])
    else:
        team_features["MasseyMean"] = np.nan
        if config.include_massey_details:
            team_features["MasseyStd"] = np.nan
            team_features["MasseyBest"] = np.nan
            team_features["MasseyCount"] = np.nan

    if config.use_tourney_features and tourney_df is not None:
        tourney_features = compute_tourney_experience(tourney_df, seeds_df)
        team_features = team_features.merge(tourney_features, on=["Season", "TeamID"], how="left")
        if config.use_metastack_features:
            tourney_elo = feat_tourney_elo_snapshot(tourney_df)
            team_features = team_features.merge(tourney_elo, on=["Season", "TeamID"], how="left")
    else:
        for column in [
            "TourneyApps",
            "TourneyWPG",
            "DeepRunRate",
            "TourneySeedAvg",
            "AvgHistSeed",
            "BestHistSeed",
            "TourneyElo",
        ]:
            team_features[column] = np.nan

    if config.use_coach_features and coaches_df is not None:
        coach_features = compute_coach_tourney_records(coaches_df, tourney_df if tourney_df is not None else games.iloc[0:0])
        team_features = team_features.merge(coach_features, on=["Season", "TeamID"], how="left")
    else:
        team_features["CoachTWR"] = np.nan

    team_features["SeedAvailable"] = team_features["SeedAvailable"].fillna(0.0)
    team_features["FormDeltaWinRate"] = team_features["RecentWinRate"] - team_features["WinRate"]
    team_features["FormDeltaMargin"] = team_features["RecentAvgMargin"] - team_features["AvgMargin"]
    team_features["FormDeltaNetRating"] = team_features["RecentNetRating"] - team_features["NetRating"]

    if config.use_pyth_residual:
        team_features["PythResidual"] = team_features["WinRate"] - team_features["PythWR"]
    if "TourneyElo" not in team_features.columns:
        team_features["TourneyElo"] = team_features["Elo"]
    else:
        team_features["TourneyElo"] = team_features["TourneyElo"].fillna(team_features["Elo"])
    team_features["SOSNetRating"] = team_features["SOSNetRating"].fillna(team_features["SOS"] - 1500.0)

    if config.use_conference_features:
        team_features = add_conference_features(team_features, team_conferences)
    elif config.use_metastack_features:
        team_features = add_conference_features(team_features, team_conferences)

    if config.use_metastack_features and tourney_df is not None:
        conference_history = compute_conference_tourney_history(team_conferences, tourney_df)
        conference_map = team_conferences[["Season", "TeamID", "ConfAbbrev"]].drop_duplicates()
        team_features = (
            team_features.merge(conference_map, on=["Season", "TeamID"], how="left")
            .merge(conference_history, on=["Season", "ConfAbbrev"], how="left")
            .drop(columns=["ConfAbbrev"])
        )
    else:
        team_features["ConfTourneyWinPct"] = np.nan
        team_features["ConfTourneyMargin"] = np.nan

    fill_zero_cols = [
        "EloMid",
        "EloMomentum",
        "EloTrend",
        "EloStd",
        "Last10WinRate",
        "Last10Margin",
        "Last10NetRating",
        "Late5WinRate",
        "Late5Margin",
        "Late5NetRating",
        "Late5OffRating",
        "Late5DefRating",
        "SeasonMomentum",
        "AdjOffRatingKP",
        "AdjDefRatingKP",
        "AdjNetRatingKP",
        "MasseyPC1",
        "MasseyPC2",
        "MasseyPC3",
        "AvgHistSeed",
        "BestHistSeed",
        "ConfTourneyWinPct",
        "ConfTourneyMargin",
        "FTRateStd",
        "PythResidual",
    ]
    for column in fill_zero_cols:
        if column in team_features.columns:
            team_features[column] = team_features[column].fillna(0.0)

    return team_features


def parse_submission(sample_submission: pd.DataFrame) -> pd.DataFrame:
    parsed = sample_submission.copy()
    parts = parsed["ID"].str.split("_", expand=True)
    parsed["Season"] = parts[0].astype(int)
    parsed["Team1ID"] = parts[1].astype(int)
    parsed["Team2ID"] = parts[2].astype(int)
    parsed["Gender"] = np.where(parsed["Team1ID"] < 3000, "M", "W")
    return parsed


def build_direct_matchup_features(
    seasons: list[int],
    tourney_df: pd.DataFrame,
    seeds_df: pd.DataFrame,
    include_h2h: bool,
    include_seed_matchup_prior: bool,
    regular_season_games: pd.DataFrame | None = None,
    include_regular_h2h: bool = False,
) -> pd.DataFrame | None:
    direct_df: pd.DataFrame | None = None
    if include_h2h:
        direct_df = compute_h2h_by_season(tourney_df, seasons)

    if include_regular_h2h and regular_season_games is not None:
        regular_h2h = compute_regular_h2h_features(regular_season_games)
        direct_df = regular_h2h if direct_df is None else direct_df.merge(
            regular_h2h,
            on=["Season", "Team1ID", "Team2ID"],
            how="outer",
        )

    if include_seed_matchup_prior:
        seed_prior = compute_seed_matchup_prior_by_season(tourney_df, seeds_df, seasons)
        season_seed = feat_seeds(seeds_df)
        seed_pairs = (
            season_seed.rename(columns={"TeamID": "Team1ID", "SeedNum": "Seed1"})
            .merge(
                season_seed.rename(columns={"TeamID": "Team2ID", "SeedNum": "Seed2"}),
                on="Season",
                how="inner",
            )
        )
        seed_pairs = seed_pairs[seed_pairs["Team1ID"] < seed_pairs["Team2ID"]].copy()
        seed_pairs["SeedLow"] = seed_pairs[["Seed1", "Seed2"]].min(axis=1)
        seed_pairs["SeedHigh"] = seed_pairs[["Seed1", "Seed2"]].max(axis=1)
        seed_pairs = seed_pairs.merge(
            seed_prior.rename(columns={"Seed1": "SeedLow", "Seed2": "SeedHigh"}),
            on=["Season", "SeedLow", "SeedHigh"],
            how="left",
        )[["Season", "Team1ID", "Team2ID", "SeedMatchupPrior"]]
        direct_df = seed_pairs if direct_df is None else direct_df.merge(
            seed_pairs,
            on=["Season", "Team1ID", "Team2ID"],
            how="outer",
        )

    return direct_df


def build_matchup_df(
    matchups_df: pd.DataFrame,
    team_features: pd.DataFrame,
    team_feature_cols: list[str],
    use_matchup_interactions: bool,
    direct_matchup_features_df: pd.DataFrame | None = None,
    use_seed_matchup_prior: bool = False,
    use_matchup_probability_features: bool = False,
    use_absolute_matchup_diffs: bool = False,
    use_metastack_features: bool = False,
    use_market_style_features: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    matchup_df = matchups_df.copy()
    team1 = team_features.add_prefix("T1_").rename(columns={"T1_Season": "Season", "T1_TeamID": "Team1ID"})
    team2 = team_features.add_prefix("T2_").rename(columns={"T2_Season": "Season", "T2_TeamID": "Team2ID"})
    matchup_df = matchup_df.merge(team1, on=["Season", "Team1ID"], how="left")
    matchup_df = matchup_df.merge(team2, on=["Season", "Team2ID"], how="left")

    matchup_features: list[str] = []
    for column in team_feature_cols:
        team1_column = f"T1_{column}"
        team2_column = f"T2_{column}"
        if team1_column not in matchup_df.columns or team2_column not in matchup_df.columns:
            continue
        diff_column = f"Diff_{column}"
        matchup_df[diff_column] = matchup_df[team1_column] - matchup_df[team2_column]
        if column == "SeedNum":
            matchup_df[diff_column] = -matchup_df[diff_column]
        matchup_features.append(diff_column)

    if direct_matchup_features_df is not None:
        matchup_df = matchup_df.merge(
            direct_matchup_features_df,
            on=["Season", "Team1ID", "Team2ID"],
            how="left",
        )
        if "H2H_WinRate" in matchup_df.columns:
            matchup_df["H2H_WinRate"] = matchup_df["H2H_WinRate"].fillna(0.5)
            matchup_df["H2H_Games"] = matchup_df["H2H_Games"].fillna(0)
            matchup_features.extend(["H2H_WinRate", "H2H_Games"])
        if use_seed_matchup_prior and "SeedMatchupPrior" in matchup_df.columns:
            matchup_df["SeedMatchupPrior"] = matchup_df["SeedMatchupPrior"].fillna(0.65)
            matchup_features.append("SeedMatchupPrior")
        for column, default in [
            ("RegularH2HWinRate", 0.5),
            ("RegularH2HMargin", 0.0),
            ("RegularH2HPlayed", 0.0),
            ("RegularH2HGames", 0.0),
        ]:
            if column in matchup_df.columns:
                matchup_df[column] = matchup_df[column].fillna(default)
                matchup_features.append(column)

    if use_matchup_interactions:
        seed_diff = matchup_df["Diff_SeedNum"] if "Diff_SeedNum" in matchup_df else pd.Series(0.0, index=matchup_df.index)
        net_diff = matchup_df["Diff_NetRating"] if "Diff_NetRating" in matchup_df else pd.Series(0.0, index=matchup_df.index)
        form_net_diff = (
            matchup_df["Diff_FormDeltaNetRating"]
            if "Diff_FormDeltaNetRating" in matchup_df
            else pd.Series(0.0, index=matchup_df.index)
        )
        pyth_diff = matchup_df["Diff_PythWR"] if "Diff_PythWR" in matchup_df else pd.Series(0.0, index=matchup_df.index)
        matchup_df["Abs_Diff_Elo"] = matchup_df["Diff_Elo"].abs()
        matchup_df["Abs_Diff_SeedNum"] = seed_diff.abs()
        matchup_df["Abs_Diff_NetRating"] = net_diff.abs()
        matchup_df["EloSeedInteraction"] = matchup_df["Diff_Elo"] * seed_diff.fillna(0)
        matchup_df["NetSeedInteraction"] = net_diff.fillna(0) * seed_diff.fillna(0)
        matchup_df["FormEloInteraction"] = form_net_diff.fillna(0) * matchup_df["Diff_Elo"]
        matchup_df["PythEloInteraction"] = pyth_diff.fillna(0) * matchup_df["Diff_Elo"]
        matchup_features.extend(MATCHUP_INTERACTION_FEATURES)

    if use_matchup_probability_features:
        elo_diff = matchup_df["Diff_Elo"] if "Diff_Elo" in matchup_df else pd.Series(0.0, index=matchup_df.index)
        seed_diff = matchup_df["Diff_SeedNum"] if "Diff_SeedNum" in matchup_df else pd.Series(0.0, index=matchup_df.index)
        net_diff = matchup_df["Diff_NetRating"] if "Diff_NetRating" in matchup_df else pd.Series(0.0, index=matchup_df.index)
        pyth_diff = matchup_df["Diff_PythWR"] if "Diff_PythWR" in matchup_df else pd.Series(0.0, index=matchup_df.index)
        matchup_df["EloWinProb"] = 1.0 / (1.0 + 10.0 ** (-elo_diff.fillna(0) / 400.0))
        matchup_df["SeedWinProb"] = 1.0 / (1.0 + np.exp(-0.4 * seed_diff.fillna(0)))
        matchup_df["EloNetInteraction"] = elo_diff.fillna(0) * net_diff.fillna(0)
        matchup_df["SeedPythInteraction"] = seed_diff.fillna(0) * pyth_diff.fillna(0)
        matchup_features.extend(MATCHUP_PROBABILITY_FEATURES)

    if use_market_style_features:
        probabilities: list[pd.Series] = []
        if "Diff_Elo" in matchup_df:
            probabilities.append(1.0 / (1.0 + 10.0 ** (-matchup_df["Diff_Elo"].fillna(0.0) / 400.0)))
        if "Diff_TourneyElo" in matchup_df:
            matchup_df["TourneyEloWinProb"] = 1.0 / (1.0 + 10.0 ** (-matchup_df["Diff_TourneyElo"].fillna(0.0) / 400.0))
            probabilities.append(matchup_df["TourneyEloWinProb"])
        if "Diff_AdjNetRatingKP" in matchup_df:
            matchup_df["AdjNetWinProb"] = 1.0 / (1.0 + np.exp(-0.11 * matchup_df["Diff_AdjNetRatingKP"].fillna(0.0)))
            probabilities.append(matchup_df["AdjNetWinProb"])
        if "Diff_MasseyMean" in matchup_df:
            matchup_df["MasseyWinProb"] = 1.0 / (1.0 + np.exp(-5.0 * matchup_df["Diff_MasseyMean"].fillna(0.0)))
            probabilities.append(matchup_df["MasseyWinProb"])
        if "SeedWinProb" in matchup_df:
            probabilities.append(matchup_df["SeedWinProb"])

        if probabilities:
            prob_matrix = np.column_stack([np.asarray(series) for series in probabilities])
            matchup_df["ConsensusWinProb"] = prob_matrix.mean(axis=1)
            matchup_df["SignalDisagreement"] = prob_matrix.std(axis=1)
            matchup_df["ConsensusProbGap"] = np.abs(matchup_df["ConsensusWinProb"] - 0.5)
            matchup_df["MarketEdgeOverSeed"] = matchup_df["ConsensusWinProb"] - matchup_df.get(
                "SeedWinProb",
                pd.Series(0.5, index=matchup_df.index),
            )
            matchup_df["MarketEdgeOverElo"] = matchup_df["ConsensusWinProb"] - matchup_df.get(
                "EloWinProb",
                pd.Series(0.5, index=matchup_df.index),
            )
            matchup_features.extend([feature for feature in MARKET_STYLE_MATCHUP_FEATURES if feature in matchup_df.columns])

    if use_absolute_matchup_diffs or use_metastack_features:
        for base_name in [
            "Elo",
            "TourneyElo",
            "EloMomentum",
            "AdjNetRatingKP",
            "SeedEloGap",
        ]:
            diff_name = f"Diff_{base_name}"
            abs_name = f"AbsDiff_{base_name}"
            if diff_name in matchup_df.columns:
                matchup_df[abs_name] = matchup_df[diff_name].abs()
                matchup_features.append(abs_name)

    if use_metastack_features:
        matchup_df["LogEloRatio"] = np.log(np.clip(matchup_df["T1_Elo"], 1.0, None) / np.clip(matchup_df["T2_Elo"], 1.0, None))
        matchup_df["LogTourneyEloRatio"] = np.log(
            np.clip(matchup_df["T1_TourneyElo"], 1.0, None) / np.clip(matchup_df["T2_TourneyElo"], 1.0, None)
        )
        matchup_df["SeedPairSum"] = matchup_df["T1_SeedNum"].fillna(8.5) + matchup_df["T2_SeedNum"].fillna(8.5)
        matchup_df["SeedUpsetFlag"] = (matchup_df["Diff_SeedNum"].fillna(0) < 0).astype(float)
        matchup_df["SameSeedRegion"] = (
            matchup_df["T1_SeedRegion"].fillna("") == matchup_df["T2_SeedRegion"].fillna("")
        ).astype(float)
        matchup_df["T1_SeedEloGap"] = matchup_df["T1_Elo"] - 30.0 * (17.0 - matchup_df["T1_SeedNum"].fillna(8.5))
        matchup_df["T2_SeedEloGap"] = matchup_df["T2_Elo"] - 30.0 * (17.0 - matchup_df["T2_SeedNum"].fillna(8.5))
        matchup_df["Diff_SeedEloGap"] = matchup_df["T1_SeedEloGap"] - matchup_df["T2_SeedEloGap"]
        matchup_df["AbsDiff_SeedEloGap"] = matchup_df["Diff_SeedEloGap"].abs()
        matchup_df["T1_NetSOSComposite"] = matchup_df["T1_NetRating"] + 0.5 * matchup_df["T1_SOSNetRating"].fillna(0.0)
        matchup_df["T2_NetSOSComposite"] = matchup_df["T2_NetRating"] + 0.5 * matchup_df["T2_SOSNetRating"].fillna(0.0)
        matchup_df["Diff_NetSOSComposite"] = matchup_df["T1_NetSOSComposite"] - matchup_df["T2_NetSOSComposite"]
        matchup_df["Diff_Late5DefAdvantage"] = matchup_df["T2_Late5DefRating"] - matchup_df["T1_Late5DefRating"]
        matchup_df["FormPowerInteraction"] = matchup_df["Diff_Last10NetRating"].fillna(0.0) * matchup_df["Diff_Elo"].fillna(0.0)
        matchup_df["IDGap"] = (matchup_df["Team1ID"] - matchup_df["Team2ID"]).abs().astype(float)
        matchup_features.extend(
            [
                "LogEloRatio",
                "LogTourneyEloRatio",
                "SeedPairSum",
                "SeedUpsetFlag",
                "SameSeedRegion",
                "Diff_SeedEloGap",
                "AbsDiff_SeedEloGap",
                "T1_NetSOSComposite",
                "T2_NetSOSComposite",
                "Diff_NetSOSComposite",
                "Diff_Late5DefAdvantage",
                "FormPowerInteraction",
                "IDGap",
            ]
        )

        explicit_features = [
            feature
            for feature in METASTACK_MATCHUP_FEATURES
            if feature in matchup_df.columns and matchup_df[feature].notna().any()
        ]
        matchup_features = explicit_features

    return matchup_df, matchup_features


def build_training_data(
    tournament_games: pd.DataFrame,
    team_features: pd.DataFrame,
    team_feature_cols: list[str],
    use_matchup_interactions: bool,
    direct_matchup_features_df: pd.DataFrame | None = None,
    use_seed_matchup_prior: bool = False,
    use_matchup_probability_features: bool = False,
    use_absolute_matchup_diffs: bool = False,
    use_metastack_features: bool = False,
    use_market_style_features: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    training = tournament_games.copy()
    training["Team1ID"] = training[["WTeamID", "LTeamID"]].min(axis=1)
    training["Team2ID"] = training[["WTeamID", "LTeamID"]].max(axis=1)
    training["Target"] = (training["WTeamID"] == training["Team1ID"]).astype(int)
    matchup_df, matchup_features = build_matchup_df(
        training,
        team_features,
        team_feature_cols,
        use_matchup_interactions,
        direct_matchup_features_df=direct_matchup_features_df,
        use_seed_matchup_prior=use_seed_matchup_prior,
        use_matchup_probability_features=use_matchup_probability_features,
        use_absolute_matchup_diffs=use_absolute_matchup_diffs,
        use_metastack_features=use_metastack_features,
        use_market_style_features=use_market_style_features,
    )
    return matchup_df, matchup_features


def build_model_factories(config: ExperimentConfig) -> dict[str, callable]:
    if config.use_meta_stack:
        factories: dict[str, callable] = {
            "lr": lambda: Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", LogisticRegression(C=0.32, max_iter=7000, random_state=RANDOM_SEED)),
                ]
            ),
            "hgb_deep": lambda: Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        HistGradientBoostingClassifier(
                            learning_rate=0.018,
                            max_depth=6,
                            max_iter=1200,
                            min_samples_leaf=14,
                            l2_regularization=0.07,
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            ),
            "hgb_wide": lambda: Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        HistGradientBoostingClassifier(
                            learning_rate=0.025,
                            max_depth=3,
                            max_iter=900,
                            min_samples_leaf=22,
                            l2_regularization=0.05,
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            ),
        }
        if config.use_lgbm_model:
            factories["lgbm"] = lambda: LGBMClassifier(
                objective="binary",
                metric="binary_logloss",
                n_estimators=3200,
                learning_rate=0.012,
                num_leaves=63,
                max_depth=-1,
                min_child_samples=22,
                subsample=0.88,
                colsample_bytree=0.82,
                reg_alpha=0.10,
                reg_lambda=1.4,
                random_state=RANDOM_SEED,
                n_jobs=-1,
                verbosity=-1,
            )
        if config.use_catboost_model:
            factories["catboost"] = lambda: CatBoostClassifier(
                iterations=2600,
                depth=6,
                learning_rate=0.018,
                loss_function="Logloss",
                eval_metric="Logloss",
                l2_leaf_reg=4.5,
                random_seed=RANDOM_SEED,
                verbose=False,
                allow_writing_files=False,
            )
        if config.use_extra_trees:
            factories["extra"] = lambda: Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        ExtraTreesClassifier(
                            n_estimators=600,
                            max_depth=None,
                            min_samples_leaf=2,
                            random_state=RANDOM_SEED,
                            n_jobs=-1,
                        ),
                    ),
                ]
            )
        return factories

    factories: dict[str, callable] = {
        "lgb": lambda: LGBMClassifier(
            objective="binary",
            metric="binary_logloss",
            n_estimators=config.n_estimators,
            learning_rate=config.lgb_learning_rate,
            num_leaves=config.lgb_num_leaves,
            min_child_samples=config.lgb_min_child_samples,
            subsample=config.lgb_subsample,
            colsample_bytree=config.lgb_colsample_bytree,
            random_state=RANDOM_SEED,
            verbose=-1,
        ),
        "cat": lambda: CatBoostClassifier(
            iterations=config.cat_iterations if config.cat_iterations is not None else config.n_estimators,
            learning_rate=config.cat_learning_rate,
            depth=config.cat_depth,
            l2_leaf_reg=config.cat_l2_leaf_reg,
            bagging_temperature=config.cat_bagging_temperature,
            random_strength=config.cat_random_strength,
            loss_function="Logloss",
            eval_metric="Logloss",
            random_seed=RANDOM_SEED,
            verbose=False,
        ),
        "lr": lambda: Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(C=config.lr_c, max_iter=2000, random_state=RANDOM_SEED)),
            ]
        ),
    }
    if config.use_hist_gbm:
        factories["hgb"] = lambda: Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        learning_rate=0.04,
                        max_depth=6,
                        max_iter=max(250, config.n_estimators),
                        min_samples_leaf=20,
                        l2_regularization=1.0,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )
    if config.use_xgb_model and HAS_XGB:
        factories["xgb"] = lambda: Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=config.xgb_n_estimators,
                        learning_rate=config.xgb_learning_rate,
                        max_depth=config.xgb_max_depth,
                        min_child_weight=3,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_alpha=0.1,
                        reg_lambda=1.5,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        tree_method="hist",
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                        verbosity=0,
                    ),
                ),
            ]
        )
    if config.use_extra_trees_regular:
        factories["extra"] = lambda: Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    ExtraTreesClassifier(
                        n_estimators=config.extra_trees_n_estimators,
                        max_depth=None,
                        min_samples_leaf=2,
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    return factories


def fit_model(
    model_name: str,
    model,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_valid: pd.DataFrame | None = None,
    y_valid: np.ndarray | None = None,
    sample_weight_train: np.ndarray | None = None,
) -> None:
    if model_name in {"lgb", "lgbm"}:
        if x_valid is not None and y_valid is not None:
            model.fit(
                x_train,
                y_train,
                sample_weight=sample_weight_train,
                eval_set=[(x_valid, y_valid)],
                callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(-1)],
            )
        else:
            model.fit(x_train, y_train, sample_weight=sample_weight_train, callbacks=[lgb.log_evaluation(-1)])
        return
    if model_name in {"cat", "catboost"}:
        if x_valid is not None and y_valid is not None:
            model.fit(x_train, y_train, sample_weight=sample_weight_train, eval_set=(x_valid, y_valid), use_best_model=False)
        else:
            model.fit(x_train, y_train, sample_weight=sample_weight_train)
        return
    if model_name == "lr":
        fit_params = {}
        if sample_weight_train is not None:
            fit_params["model__sample_weight"] = sample_weight_train
        model.fit(x_train, y_train, **fit_params)
        return
    if model_name in {"hgb", "hgb_deep", "hgb_wide", "extra", "xgb"}:
        fit_params = {}
        if sample_weight_train is not None:
            fit_params["model__sample_weight"] = sample_weight_train
        model.fit(x_train, y_train, **fit_params)
        return
    if model_name == "margin_reg":
        return  # handled separately
    model.fit(x_train, y_train)


def predict_proba(model_name: str, model, features: pd.DataFrame) -> np.ndarray:
    if model_name == "margin_reg":
        regressor, sigma = model
        raw = regressor.predict(features)
        return clip_probs(safe_sigmoid(raw / max(sigma, 1.0)))
    if model_name in {"lgb", "lgbm", "cat", "catboost"}:
        return model.predict_proba(features)[:, 1]
    return model.predict_proba(features)[:, 1]


def compute_blend_weights(oof_predictions: dict[str, np.ndarray], y_true: np.ndarray) -> dict[str, float]:
    losses = {name: log_loss(y_true, clip_probs(preds)) for name, preds in oof_predictions.items()}
    raw_weights = {name: 1.0 / max(loss, 1e-6) for name, loss in losses.items()}
    total = sum(raw_weights.values())
    return {name: weight / total for name, weight in raw_weights.items()}


def compute_scipy_blend_weights(oof_predictions: dict[str, np.ndarray], y_true: np.ndarray, use_brier: bool = False) -> dict[str, float]:
    """Optimize ensemble weights by minimizing log-loss (default) or Brier score via scipy."""
    model_names = list(oof_predictions.keys())
    preds_matrix = np.column_stack([clip_probs(oof_predictions[name]) for name in model_names])
    n_models = len(model_names)

    def objective(w):
        w_norm = np.exp(w) / np.exp(w).sum()  # softmax to ensure sum=1
        blended = preds_matrix @ w_norm
        if use_brier:
            return brier_score_loss(y_true, np.clip(blended, 0.01, 0.99))
        return log_loss(y_true, clip_probs(blended))

    # Initialize with equal weights in log-space
    w0 = np.zeros(n_models)
    result = scipy_minimize(objective, w0, method="Nelder-Mead",
                            options={"maxiter": 5000, "xatol": 1e-6, "fatol": 1e-8})
    w_opt = np.exp(result.x) / np.exp(result.x).sum()
    return {name: float(w) for name, w in zip(model_names, w_opt)}


def available_feature_columns(training_df: pd.DataFrame, feature_cols: list[str]) -> list[str]:
    return [col for col in feature_cols if col in training_df.columns and training_df[col].notna().any()]


def select_feature_columns(
    training_df: pd.DataFrame,
    feature_cols: list[str],
    config: ExperimentConfig,
) -> list[str]:
    drop_features = set(config.drop_features)
    available = [feature for feature in available_feature_columns(training_df, feature_cols) if feature not in drop_features]
    if not config.use_meta_stack:
        return available

    explicit = [feature for feature in METASTACK_MATCHUP_FEATURES if feature in available]
    return explicit if explicit else available


def shadow_feature_selection(
    x: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_rounds: int = 5,
    threshold: float = 0.40,
) -> list[str]:
    """Boruta-style selection: keep features that beat shadow (permuted) max importance >= threshold of rounds."""
    rng = np.random.RandomState(RANDOM_SEED)
    feature_names = list(x.columns)
    hit_counts = {f: 0 for f in feature_names}
    for round_i in range(n_rounds):
        shadow = x.apply(lambda col: rng.permutation(col.values))
        shadow.columns = [f"_shadow_{c}" for c in shadow.columns]
        combined = pd.concat([x, shadow], axis=1)
        probe = LGBMClassifier(
            n_estimators=100,
            num_leaves=31,
            learning_rate=0.05,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED + round_i,
            verbose=-1,
        )
        probe.fit(combined, y)
        importances = dict(zip(combined.columns, probe.feature_importances_))
        shadow_max = max(importances[c] for c in shadow.columns)
        for f in feature_names:
            if importances[f] > shadow_max:
                hit_counts[f] += 1
    selected = [f for f in feature_names if hit_counts[f] >= threshold * n_rounds]
    if len(selected) < 5:
        top_features = sorted(feature_names, key=lambda f: hit_counts[f], reverse=True)
        selected = top_features[:max(5, len(selected))]
    return selected


def favourite_longshot_correction(probs: np.ndarray, alpha: float = 0.90) -> np.ndarray:
    """Push probabilities away from 0.5 to correct favourite-longshot bias.

    Uses power transformation: p' = p^alpha / (p^alpha + (1-p)^alpha)
    alpha < 1 pushes toward extremes (corrects underconfidence on favorites).
    """
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    p_alpha = p ** alpha
    q_alpha = (1.0 - p) ** alpha
    return p_alpha / (p_alpha + q_alpha)


def symmetric_augment(x_train: pd.DataFrame, y_train: np.ndarray, w_train: np.ndarray | None = None) -> tuple[pd.DataFrame, np.ndarray, np.ndarray | None]:
    """Duplicate training rows with T1/T2 swapped: negate Diff_ features, flip Target."""
    x_mirror = x_train.copy()
    for col in x_mirror.columns:
        if col.startswith("Diff_") or col in (
            "EloSeedInteraction", "NetSeedInteraction", "FormEloInteraction",
            "PythEloInteraction", "EloNetInteraction", "SeedPythInteraction",
            "EloWinProb", "SeedWinProb", "ConsensusWinProb",
            "MarketEdgeOverSeed", "MarketEdgeOverElo",
            "LogEloRatio", "LogTourneyEloRatio",
            "SeedUpsetFlag", "FormPowerInteraction",
            "H2H_WinRate", "RegularH2HWinRate", "RegularH2HMargin",
            "SeedMatchupPrior",
        ):
            if col in ("EloWinProb", "SeedWinProb", "ConsensusWinProb",
                        "SeedMatchupPrior", "H2H_WinRate", "RegularH2HWinRate"):
                x_mirror[col] = 1.0 - x_mirror[col]
            elif col == "SeedUpsetFlag":
                pass  # absolute feature, no flip
            else:
                x_mirror[col] = -x_mirror[col]
    # Abs features stay the same (Abs_Diff_*)
    x_aug = pd.concat([x_train, x_mirror], ignore_index=True)
    y_aug = np.concatenate([y_train, 1 - y_train])
    w_aug = np.concatenate([w_train, w_train]) if w_train is not None else None
    return x_aug, y_aug, w_aug


def mixup_augment(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    w_train: np.ndarray | None = None,
    alpha: float = 0.2,
    n_samples: int = 0,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray | None]:
    """Create mixup-augmented samples by interpolating between random pairs.

    Produces soft labels (y in [0,1]) which help calibration.
    """
    rng = np.random.RandomState(RANDOM_SEED)
    n = len(x_train)
    n_mix = n_samples if n_samples > 0 else n
    # Sample random pairs
    idx_a = rng.randint(0, n, size=n_mix)
    idx_b = rng.randint(0, n, size=n_mix)
    lam = rng.beta(alpha, alpha, size=n_mix)
    lam_2d = lam.reshape(-1, 1)

    x_vals = x_train.values
    x_mix = lam_2d * x_vals[idx_a] + (1 - lam_2d) * x_vals[idx_b]
    y_mix = lam * y_train[idx_a] + (1 - lam) * y_train[idx_b]

    # Round soft labels to 0/1 for classifiers (LGB/Cat/LR need binary targets).
    # Feature interpolation still provides regularization.
    y_mix = np.round(y_mix).astype(y_train.dtype)
    x_combined = pd.concat([x_train, pd.DataFrame(x_mix, columns=x_train.columns)], ignore_index=True)
    y_combined = np.concatenate([y_train, y_mix])
    if w_train is not None:
        w_mix = lam * w_train[idx_a] + (1 - lam) * w_train[idx_b]
        w_combined = np.concatenate([w_train, w_mix])
    else:
        w_combined = None
    return x_combined, y_combined, w_combined


def select_recency_decay(config: ExperimentConfig, gender_label: str) -> float | None:
    if gender_label == "M" and config.recency_decay_men is not None:
        return config.recency_decay_men
    if gender_label == "W" and config.recency_decay_women is not None:
        return config.recency_decay_women
    return config.recency_decay


def fit_adaptive_calibrator(preds: np.ndarray, y_true: np.ndarray, use_spline: bool = False):
    clipped = clip_probs(np.asarray(preds, dtype="float32"))
    y_true = np.asarray(y_true)
    if use_spline and len(clipped) >= 200 and np.unique(clipped).size > 1:
        calibrator = SplineCalibrator(k=5)
        calibrator.fit(clipped, y_true)
        return calibrator
    if len(clipped) >= 200 and np.unique(clipped).size > 1:
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(clipped, y_true)
        return calibrator
    if len(clipped) >= 50 and np.unique(y_true).size > 1:
        lr = LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_SEED)
        lr.fit(clipped.reshape(-1, 1), y_true)
        return PlattWrapper(lr)
    return IdentityCalibrator()


def cv_meta_alpha(
    oof_stack: np.ndarray,
    y_valid: np.ndarray,
    seasons_valid: np.ndarray,
    val_seasons: list[int],
) -> float:
    meta_seasons_present = [season for season in val_seasons if (seasons_valid == season).any()]
    if len(meta_seasons_present) < 3:
        return 0.5

    recent_two = set(meta_seasons_present[-2:])
    train_mask = np.array([season not in recent_two for season in seasons_valid], dtype=bool)
    valid_mask = ~train_mask
    if train_mask.sum() < 10 or valid_mask.sum() < 10:
        return 0.5

    best_alpha = 0.5
    best_brier = float("inf")
    for alpha in [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]:
        model = LogitRidgeMeta(alpha=alpha)
        model.fit(oof_stack[train_mask], y_valid[train_mask])
        preds = clip_probs(model.predict(oof_stack[valid_mask]))
        brier = brier_score_loss(y_valid[valid_mask], preds)
        if brier < best_brier:
            best_brier = brier
            best_alpha = alpha
    return best_alpha


def run_pseudo_stage2_holdout(
    training_df: pd.DataFrame,
    feature_cols: list[str],
    config: ExperimentConfig,
    gender_label: str,
) -> pd.DataFrame:
    holdout_seasons = [season for season in config.pseudo_s2_holdout_seasons if season in training_df["Season"].unique()]
    if not holdout_seasons:
        return pd.DataFrame(columns=["gender", "season", "brier", "n_games"])

    decay = select_recency_decay(config, gender_label)
    rows: list[dict[str, object]] = []
    y = training_df["Target"].to_numpy()
    seasons = training_df["Season"].to_numpy()
    model_factories = build_model_factories(config)

    for holdout in holdout_seasons:
        train_idx = seasons < holdout
        valid_idx = seasons == holdout
        if train_idx.sum() == 0 or valid_idx.sum() == 0:
            continue

        x_train = training_df.iloc[train_idx][feature_cols]
        x_valid = training_df.iloc[valid_idx][feature_cols]
        y_train = y[train_idx]
        y_valid = y[valid_idx]
        if decay is not None:
            sample_weight_train = decay ** (seasons[train_idx].max() - seasons[train_idx])
            sample_weight_train = sample_weight_train / np.mean(sample_weight_train)
        else:
            sample_weight_train = None

        preds_dict: dict[str, np.ndarray] = {}
        for model_name, factory in model_factories.items():
            model = factory()
            try:
                fit_model(
                    model_name,
                    model,
                    x_train,
                    y_train,
                    x_valid,
                    y_valid,
                    sample_weight_train=sample_weight_train,
                )
                preds_dict[model_name] = clip_probs(predict_proba(model_name, model, x_valid))
            except Exception:
                continue

        if not preds_dict:
            continue

        if len(preds_dict) == 1:
            blended = next(iter(preds_dict.values()))
        else:
            logits = np.column_stack([safe_logit(preds) for preds in preds_dict.values()])
            blended = clip_probs(safe_sigmoid(logits.mean(axis=1)))

        rows.append(
            {
                "gender": gender_label,
                "season": holdout,
                "brier": brier_score_loss(y_valid, blended),
                "n_games": int(valid_idx.sum()),
            }
        )

    pseudo_df = pd.DataFrame(rows)
    if pseudo_df.empty:
        return pseudo_df

    weighted_mean = np.average(pseudo_df["brier"], weights=pseudo_df["n_games"])
    pseudo_df = pd.concat(
        [
            pseudo_df,
            pd.DataFrame(
                [{"gender": gender_label, "season": "Weighted Mean", "brier": weighted_mean, "n_games": pseudo_df["n_games"].sum()}]
            ),
        ],
        ignore_index=True,
    )
    return pseudo_df


def evaluate_gender_temporal_stack(
    training_df: pd.DataFrame,
    feature_cols: list[str],
    config: ExperimentConfig,
    gender_label: str,
) -> dict:
    selected_features = select_feature_columns(training_df, feature_cols, config)
    y = training_df["Target"].to_numpy()
    seasons = training_df["Season"].to_numpy()
    val_seasons = [season for season in config.val_seasons if season in seasons]
    if not val_seasons:
        raise RuntimeError(f"No validation seasons available for {config.name} ({gender_label}).")

    decay = select_recency_decay(config, gender_label)
    model_factories = build_model_factories(config)
    model_names = list(model_factories.keys())
    oof_predictions = {name: np.full(len(training_df), np.nan, dtype="float32") for name in model_names}
    disabled_models: set[str] = set()
    fold_rows: list[dict[str, object]] = []

    for holdout in val_seasons:
        train_idx = seasons < holdout
        valid_idx = seasons == holdout
        if train_idx.sum() == 0 or valid_idx.sum() == 0:
            continue

        x_train = training_df.iloc[train_idx][selected_features]
        x_valid = training_df.iloc[valid_idx][selected_features]
        y_train = y[train_idx]
        y_valid = y[valid_idx]
        if decay is not None:
            w_train = decay ** (seasons[train_idx].max() - seasons[train_idx])
            w_train = w_train / np.mean(w_train)
        else:
            w_train = None

        row: dict[str, object] = {
            "experiment": config.name,
            "gender": gender_label,
            "fold": holdout,
            "seasons": str([holdout]),
            "n_games": int(valid_idx.sum()),
            "n_features": len(selected_features),
        }
        for model_name in model_names:
            if model_name in disabled_models:
                continue
            model = model_factories[model_name]()
            try:
                fit_model(model_name, model, x_train, y_train, x_valid, y_valid, sample_weight_train=w_train)
                preds = clip_probs(predict_proba(model_name, model, x_valid))
                oof_predictions[model_name][valid_idx] = preds
                row[f"logloss_{model_name}"] = log_loss(y_valid, preds)
                row[f"brier_{model_name}"] = brier_score_loss(y_valid, preds)
            except Exception:
                disabled_models.add(model_name)
        fold_rows.append(row)

    active_models = [name for name in model_names if name not in disabled_models and np.isfinite(oof_predictions[name]).sum() > 0]
    if not active_models:
        raise RuntimeError(f"No active models for {config.name} ({gender_label}).")

    valid_mask = np.ones(len(training_df), dtype=bool)
    for model_name in active_models:
        valid_mask &= np.isfinite(oof_predictions[model_name])
    if valid_mask.sum() == 0:
        raise RuntimeError(f"No valid OOF predictions for {config.name} ({gender_label}).")

    y_valid = y[valid_mask]
    seasons_valid = seasons[valid_mask]
    oof_stack = np.column_stack([oof_predictions[name][valid_mask] for name in active_models])
    alpha = cv_meta_alpha(oof_stack, y_valid, seasons_valid, val_seasons)
    meta_model = LogitRidgeMeta(alpha=alpha).fit(oof_stack, y_valid)
    blended = clip_probs(meta_model.predict(oof_stack))
    calibrator = fit_adaptive_calibrator(blended, y_valid, use_spline=config.use_spline_calibration)
    calibrated = clip_probs(calibrator.predict(blended))

    summary_rows: list[dict[str, object]] = []
    for model_name in active_models:
        preds = clip_probs(oof_predictions[model_name][valid_mask])
        summary_rows.append(
            {
                "experiment": config.name,
                "gender": gender_label,
                "model": model_name,
                "logloss": log_loss(y_valid, preds),
                "brier": brier_score_loss(y_valid, preds),
                "weight": np.nan,
                "n_features": len(selected_features),
            }
        )
    summary_rows.extend(
        [
            {
                "experiment": config.name,
                "gender": gender_label,
                "model": "blend",
                "logloss": log_loss(y_valid, blended),
                "brier": brier_score_loss(y_valid, blended),
                "weight": np.nan,
                "n_features": len(selected_features),
            },
            {
                "experiment": config.name,
                "gender": gender_label,
                "model": "blend_calibrated",
                "logloss": log_loss(y_valid, calibrated),
                "brier": brier_score_loss(y_valid, calibrated),
                "weight": np.nan,
                "n_features": len(selected_features),
            },
        ]
    )

    x_full = training_df[selected_features]
    if decay is not None:
        full_sample_weights = decay ** (seasons.max() - seasons)
        full_sample_weights = full_sample_weights / np.mean(full_sample_weights)
    else:
        full_sample_weights = None

    final_models = {}
    for model_name in active_models:
        model = model_factories[model_name]()
        fit_model(model_name, model, x_full, y, sample_weight_train=full_sample_weights)
        final_models[model_name] = model

    return {
        "feature_cols": selected_features,
        "fold_metrics": pd.DataFrame(fold_rows),
        "summary": pd.DataFrame(summary_rows),
        "models": final_models,
        "active_models": active_models,
        "meta_model": meta_model,
        "calibrator": calibrator,
        "pseudo_stage2": run_pseudo_stage2_holdout(training_df, selected_features, config, gender_label),
        "n_oof": int(valid_mask.sum()),
    }


def evaluate_gender(
    training_df: pd.DataFrame,
    feature_cols: list[str],
    config: ExperimentConfig,
    gender_label: str,
    seed_baseline_lookup: dict[tuple[int, int], float] | None = None,
) -> dict:
    if config.use_meta_stack:
        return evaluate_gender_temporal_stack(training_df, feature_cols, config, gender_label)

    base_features = select_feature_columns(training_df, feature_cols, config)
    if config.use_shadow_selection:
        y_shadow = training_df["Target"].to_numpy()
        groups_shadow = training_df["Season"].to_numpy()
        selected = shadow_feature_selection(training_df[base_features], y_shadow, groups_shadow)
        n_before = len(base_features)
        base_features = [f for f in base_features if f in selected]
        print(f"  Shadow selection ({gender_label}): {n_before} -> {len(base_features)} features")
    x = training_df[base_features]
    y = training_df["Target"].to_numpy()
    groups = training_df["Season"].to_numpy()
    decay = select_recency_decay(config, gender_label)
    full_sample_weights = None
    if decay is not None:
        max_season = int(np.max(groups))
        full_sample_weights = decay ** (max_season - groups)
        full_sample_weights = full_sample_weights / np.mean(full_sample_weights)

    model_factories = build_model_factories(config)
    oof_predictions = {name: np.zeros(len(training_df)) for name in model_factories}
    fold_rows: list[dict[str, object]] = []
    n_loso_splits = len(np.unique(groups)) if config.use_loso else config.n_splits
    splitter = GroupKFold(n_splits=n_loso_splits)

    # Margin regression setup
    use_margin_reg = (
        config.use_margin_regression
        and "WScore" in training_df.columns
        and "LScore" in training_df.columns
        and "WTeamID" in training_df.columns
        and "Team1ID" in training_df.columns
    )
    margin_y: np.ndarray | None = None
    margin_oof: np.ndarray | None = None
    if use_margin_reg:
        margin_y = np.where(
            training_df["WTeamID"].to_numpy() == training_df["Team1ID"].to_numpy(),
            training_df["WScore"].to_numpy() - training_df["LScore"].to_numpy(),
            training_df["LScore"].to_numpy() - training_df["WScore"].to_numpy(),
        ).astype(float)
        margin_oof = np.zeros(len(training_df))

    for fold_index, (train_idx, valid_idx) in enumerate(splitter.split(x, y, groups), start=1):
        x_train = x.iloc[train_idx][base_features]
        x_valid = x.iloc[valid_idx][base_features]
        y_train = y[train_idx]
        y_valid = y[valid_idx]
        w_train = full_sample_weights[train_idx] if full_sample_weights is not None else None
        if config.use_symmetric_augmentation:
            x_train, y_train, w_train = symmetric_augment(x_train, y_train, w_train)
        if config.use_mixup:
            x_train, y_train, w_train = mixup_augment(
                x_train, y_train, w_train,
                alpha=config.mixup_alpha,
                n_samples=config.mixup_n_samples,
            )
        valid_seasons = sorted(np.unique(groups[valid_idx]).tolist())

        row: dict[str, object] = {
            "experiment": config.name,
            "gender": gender_label,
            "fold": fold_index,
            "seasons": str(valid_seasons),
            "n_games": len(valid_idx),
            "n_features": len(base_features),
        }
        for model_name, factory in model_factories.items():
            model = factory()
            fit_model(model_name, model, x_train, y_train, x_valid, y_valid, sample_weight_train=w_train)
            preds = clip_probs(predict_proba(model_name, model, x_valid))
            oof_predictions[model_name][valid_idx] = preds
            row[f"logloss_{model_name}"] = log_loss(y_valid, preds)
            row[f"brier_{model_name}"] = brier_score_loss(y_valid, preds)

        if use_margin_reg and margin_y is not None and margin_oof is not None:
            x_train_base = x.iloc[train_idx][base_features]
            x_valid_base = x.iloc[valid_idx][base_features]
            m_y_train = margin_y[train_idx]
            if config.use_symmetric_augmentation:
                # symmetric aug for regression: mirror features (negate Diff_) + negate margin
                x_mirror_reg = x_train_base.copy()
                for col in x_mirror_reg.columns:
                    if col.startswith("Diff_") or col in (
                        "EloSeedInteraction", "NetSeedInteraction", "FormEloInteraction",
                        "PythEloInteraction", "EloNetInteraction", "SeedPythInteraction",
                        "EloWinProb", "SeedWinProb", "ConsensusWinProb",
                        "MarketEdgeOverSeed", "MarketEdgeOverElo",
                        "LogEloRatio", "LogTourneyEloRatio", "RegularH2HMargin",
                    ):
                        x_mirror_reg[col] = -x_mirror_reg[col]
                    elif col in ("H2H_WinRate", "RegularH2HWinRate", "SeedMatchupPrior"):
                        x_mirror_reg[col] = 1.0 - x_mirror_reg[col]
                x_sym = pd.concat([x_train_base, x_mirror_reg], ignore_index=True)
                m_y_sym = np.concatenate([m_y_train, -m_y_train])
            else:
                x_sym, m_y_sym = x_train_base, m_y_train
            m_reg_fold = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=config.margin_lgb_n_estimators,
                learning_rate=config.margin_lgb_lr,
                num_leaves=18,
                min_child_samples=29,
                subsample=0.882,
                colsample_bytree=0.838,
                random_state=RANDOM_SEED,
                verbose=-1,
            )
            m_reg_fold.fit(x_sym, m_y_sym, callbacks=[lgb.log_evaluation(-1)])
            margin_oof[valid_idx] = m_reg_fold.predict(x_valid_base)

        fold_rows.append(row)

    # If margin regression enabled, compute sigma and convert OOF to probability, add to blend
    if use_margin_reg and margin_y is not None and margin_oof is not None:
        sigma_margin = float(np.std(margin_y))
        margin_prob_oof = clip_probs(safe_sigmoid(margin_oof / max(sigma_margin, 1.0)))
        oof_predictions["margin_reg"] = margin_prob_oof

    final_selected_features = base_features

    if config.use_scipy_weights:
        blend_weights = compute_scipy_blend_weights(oof_predictions, y, use_brier=config.use_brier_scipy)
    else:
        blend_weights = compute_blend_weights(oof_predictions, y)
    if config.use_logit_blend:
        logits = np.column_stack(
            [safe_logit(oof_predictions[name]) for name in blend_weights]
        )
        weights_arr = np.array([blend_weights[name] for name in blend_weights])
        blended = clip_probs(safe_sigmoid(logits @ weights_arr))
    else:
        blended = sum(blend_weights[name] * oof_predictions[name] for name in blend_weights)
    calibrator = fit_adaptive_calibrator(blended, y, use_spline=config.use_spline_calibration)
    calibrated = clip_probs(calibrator.predict(blended))
    if config.use_longshot_correction:
        calibrated = clip_probs(favourite_longshot_correction(calibrated, alpha=config.longshot_alpha))
    if config.use_seed_baseline_blend and seed_baseline_lookup:
        seed1 = training_df["T1_SeedNum"].to_numpy() if "T1_SeedNum" in training_df.columns else np.full(len(calibrated), np.nan)
        seed2 = training_df["T2_SeedNum"].to_numpy() if "T2_SeedNum" in training_df.columns else np.full(len(calibrated), np.nan)
        calibrated = apply_seed_baseline_blend(calibrated, seed1, seed2, seed_baseline_lookup, weight=config.seed_baseline_weight)

    summary_rows: list[dict[str, object]] = []
    for model_name, preds in oof_predictions.items():
        summary_rows.append(
            {
                "experiment": config.name,
                "gender": gender_label,
                "model": model_name,
                "logloss": log_loss(y, clip_probs(preds)),
                "brier": brier_score_loss(y, clip_probs(preds)),
                "weight": blend_weights[model_name],
                "n_features": len(final_selected_features),
            }
        )
    summary_rows.append(
        {
            "experiment": config.name,
            "gender": gender_label,
            "model": "blend",
            "logloss": log_loss(y, clip_probs(blended)),
            "brier": brier_score_loss(y, clip_probs(blended)),
            "weight": 1.0,
            "n_features": len(final_selected_features),
        }
    )
    summary_rows.append(
        {
            "experiment": config.name,
            "gender": gender_label,
            "model": "blend_calibrated",
            "logloss": log_loss(y, calibrated),
            "brier": brier_score_loss(y, calibrated),
            "weight": 1.0,
            "n_features": len(final_selected_features),
        }
    )

    final_models = {}
    x_final = training_df[final_selected_features]
    y_final = y
    w_final = full_sample_weights
    if config.use_symmetric_augmentation:
        x_final, y_final, w_final = symmetric_augment(x_final, y_final, w_final)
    if config.use_mixup:
        x_final, y_final, w_final = mixup_augment(
            x_final, y_final, w_final,
            alpha=config.mixup_alpha,
            n_samples=config.mixup_n_samples,
        )
    for model_name, factory in model_factories.items():
        model = factory()
        fit_model(model_name, model, x_final, y_final, sample_weight_train=w_final)
        final_models[model_name] = model

    # Train final margin regressor on full training data
    if use_margin_reg and margin_y is not None:
        sigma_margin = float(np.std(margin_y))
        x_full_base = training_df[final_selected_features]
        if config.use_symmetric_augmentation:
            x_mirror_full = x_full_base.copy()
            for col in x_mirror_full.columns:
                if col.startswith("Diff_") or col in (
                    "EloSeedInteraction", "NetSeedInteraction", "FormEloInteraction",
                    "PythEloInteraction", "EloNetInteraction", "SeedPythInteraction",
                    "EloWinProb", "SeedWinProb", "ConsensusWinProb",
                    "MarketEdgeOverSeed", "MarketEdgeOverElo",
                    "LogEloRatio", "LogTourneyEloRatio", "RegularH2HMargin",
                ):
                    x_mirror_full[col] = -x_mirror_full[col]
                elif col in ("H2H_WinRate", "RegularH2HWinRate", "SeedMatchupPrior"):
                    x_mirror_full[col] = 1.0 - x_mirror_full[col]
            x_sym_full = pd.concat([x_full_base, x_mirror_full], ignore_index=True)
            m_y_sym_full = np.concatenate([margin_y, -margin_y])
        else:
            x_sym_full, m_y_sym_full = x_full_base, margin_y
        m_reg_final = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=config.margin_lgb_n_estimators,
            learning_rate=config.margin_lgb_lr,
            num_leaves=18,
            min_child_samples=29,
            subsample=0.882,
            colsample_bytree=0.838,
            random_state=RANDOM_SEED,
            verbose=-1,
        )
        m_reg_final.fit(x_sym_full, m_y_sym_full, callbacks=[lgb.log_evaluation(-1)])
        final_models["margin_reg"] = (m_reg_final, sigma_margin)

    return {
        "feature_cols": final_selected_features,
        "fold_metrics": pd.DataFrame(fold_rows),
        "summary": pd.DataFrame(summary_rows),
        "models": final_models,
        "weights": blend_weights,
        "calibrator": calibrator,
        "use_logit_blend": config.use_logit_blend,
        "longshot_alpha": config.longshot_alpha if config.use_longshot_correction else None,
        "seed_baseline_lookup": seed_baseline_lookup if config.use_seed_baseline_blend else None,
        "seed_baseline_weight": config.seed_baseline_weight if config.use_seed_baseline_blend else None,
        "pseudo_stage2": pd.DataFrame(columns=["gender", "season", "brier", "n_games"]),
    }


def predict_matchups(
    matchups_df: pd.DataFrame,
    team_features: pd.DataFrame,
    result: dict,
    team_feature_cols: list[str],
    use_matchup_interactions: bool,
    direct_matchup_features_df: pd.DataFrame | None = None,
    use_seed_matchup_prior: bool = False,
    use_matchup_probability_features: bool = False,
    use_absolute_matchup_diffs: bool = False,
    use_metastack_features: bool = False,
    use_market_style_features: bool = False,
) -> pd.DataFrame:
    pred_df, _ = build_matchup_df(
        matchups_df,
        team_features,
        team_feature_cols,
        use_matchup_interactions,
        direct_matchup_features_df=direct_matchup_features_df,
        use_seed_matchup_prior=use_seed_matchup_prior,
        use_matchup_probability_features=use_matchup_probability_features,
        use_absolute_matchup_diffs=use_absolute_matchup_diffs,
        use_metastack_features=use_metastack_features,
        use_market_style_features=use_market_style_features,
    )
    x = pred_df[result["feature_cols"]]
    if "meta_model" in result:
        stack = np.column_stack(
            [clip_probs(predict_proba(model_name, result["models"][model_name], x)) for model_name in result["active_models"]]
        )
        raw_blend = clip_probs(result["meta_model"].predict(stack))
    elif result.get("use_logit_blend", False):
        preds_list = []
        weights_list = []
        for model_name, model in result["models"].items():
            preds_list.append(safe_logit(clip_probs(predict_proba(model_name, model, x))))
            weights_list.append(result["weights"][model_name])
        logits = np.column_stack(preds_list)
        weights_arr = np.array(weights_list)
        raw_blend = clip_probs(safe_sigmoid(logits @ weights_arr))
    else:
        raw_blend = np.zeros(len(pred_df))
        for model_name, model in result["models"].items():
            raw_blend += result["weights"][model_name] * clip_probs(predict_proba(model_name, model, x))
    calibrated = clip_probs(result["calibrator"].predict(raw_blend))
    if result.get("longshot_alpha") is not None:
        calibrated = clip_probs(favourite_longshot_correction(calibrated, alpha=result["longshot_alpha"]))
    if result.get("seed_baseline_lookup") is not None:
        seed1 = pred_df["T1_SeedNum"].to_numpy() if "T1_SeedNum" in pred_df.columns else np.full(len(calibrated), np.nan)
        seed2 = pred_df["T2_SeedNum"].to_numpy() if "T2_SeedNum" in pred_df.columns else np.full(len(calibrated), np.nan)
        calibrated = apply_seed_baseline_blend(calibrated, seed1, seed2, result["seed_baseline_lookup"], weight=result["seed_baseline_weight"])
    pred_df["Pred"] = calibrated
    return pred_df[["ID", "Pred"]]


def summarize_pseudo_stage2(results: dict[str, dict], experiment_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    pseudo_frames: list[pd.DataFrame] = []
    pseudo_rows: list[dict[str, object]] = []

    for gender, result in results.items():
        pseudo_df = result.get("pseudo_stage2")
        if pseudo_df is None or pseudo_df.empty:
            continue
        pseudo_copy = pseudo_df.copy()
        pseudo_copy["experiment"] = experiment_name
        pseudo_frames.append(pseudo_copy)
        weighted = pseudo_copy[pseudo_copy["season"] == "Weighted Mean"]
        if weighted.empty:
            continue
        pseudo_rows.append(
            {
                "experiment": experiment_name,
                "gender": gender,
                "model": "pseudo_stage2",
                "logloss": np.nan,
                "brier": weighted["brier"].iloc[0],
                "weight": np.nan,
                "n_features": len(result["feature_cols"]),
            }
        )

    pseudo_combined = pd.concat(pseudo_frames, ignore_index=True) if pseudo_frames else pd.DataFrame()
    if not pseudo_combined.empty:
        valid = pseudo_combined[pseudo_combined["season"] != "Weighted Mean"].copy()
        if not valid.empty:
            overall_brier = np.average(valid["brier"], weights=valid["n_games"])
            pseudo_rows.append(
                {
                    "experiment": experiment_name,
                    "gender": "ALL",
                    "model": "pseudo_stage2",
                    "logloss": np.nan,
                    "brier": overall_brier,
                    "weight": np.nan,
                    "n_features": max(len(result["feature_cols"]) for result in results.values()),
                }
            )
    return pd.DataFrame(pseudo_rows), pseudo_combined


def run_single_experiment(
    config: ExperimentConfig,
    inputs: dict[str, pd.DataFrame],
    output_dir: Path,
    write_stage2_submission: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    team_feature_cols = get_team_feature_columns(config)
    men_seasons = sorted(set(inputs["m_tour"]["Season"].unique()).union(inputs["stage2"]["ID"].str.split("_").str[0].astype(int).unique()))
    women_seasons = sorted(set(inputs["w_tour"]["Season"].unique()).union(inputs["stage2"]["ID"].str.split("_").str[0].astype(int).unique()))

    men_team_features = build_team_features(
        inputs["m_reg"],
        inputs["m_det"],
        inputs["m_seeds"],
        inputs["m_conf"],
        recent_n_games=config.recent_n_games,
        config=config,
        tourney_df=inputs["m_tour"],
        coaches_df=inputs["m_coaches"],
        massey_df=inputs["massey"],
        elo_k_override=config.elo_k_men,
    )
    women_team_features = build_team_features(
        inputs["w_reg"],
        inputs["w_det"],
        inputs["w_seeds"],
        inputs["w_conf"],
        recent_n_games=config.recent_n_games,
        config=config,
        tourney_df=inputs["w_tour"],
        massey_df=None,
        elo_k_override=config.elo_k_women,
    )

    men_direct_matchup_features = build_direct_matchup_features(
        men_seasons,
        inputs["m_tour"],
        inputs["m_seeds"],
        include_h2h=config.use_h2h_features,
        include_seed_matchup_prior=config.use_seed_matchup_prior,
        regular_season_games=inputs["m_reg"],
        include_regular_h2h=config.use_regular_h2h_features,
    )
    women_direct_matchup_features = build_direct_matchup_features(
        women_seasons,
        inputs["w_tour"],
        inputs["w_seeds"],
        include_h2h=config.use_h2h_features,
        include_seed_matchup_prior=config.use_seed_matchup_prior,
        regular_season_games=inputs["w_reg"],
        include_regular_h2h=config.use_regular_h2h_features,
    )

    men_train, men_matchup_features = build_training_data(
        inputs["m_tour"],
        men_team_features,
        team_feature_cols,
        config.use_matchup_interactions,
        direct_matchup_features_df=men_direct_matchup_features,
        use_seed_matchup_prior=config.use_seed_matchup_prior,
        use_matchup_probability_features=config.use_matchup_probability_features,
        use_absolute_matchup_diffs=config.use_absolute_matchup_diffs,
        use_metastack_features=config.use_metastack_features,
        use_market_style_features=config.use_market_style_features,
    )
    women_train, women_matchup_features = build_training_data(
        inputs["w_tour"],
        women_team_features,
        team_feature_cols,
        config.use_matchup_interactions,
        direct_matchup_features_df=women_direct_matchup_features,
        use_seed_matchup_prior=config.use_seed_matchup_prior,
        use_matchup_probability_features=config.use_matchup_probability_features,
        use_absolute_matchup_diffs=config.use_absolute_matchup_diffs,
        use_metastack_features=config.use_metastack_features,
        use_market_style_features=config.use_market_style_features,
    )

    # Build seed baseline lookups if needed
    men_seed_lookup = build_seed_baseline_lookup(inputs["m_tour"], inputs["m_seeds"]) if config.use_seed_baseline_blend else None
    women_seed_lookup = build_seed_baseline_lookup(inputs["w_tour"], inputs["w_seeds"]) if config.use_seed_baseline_blend else None

    men_result = evaluate_gender(men_train, men_matchup_features, config, "M", seed_baseline_lookup=men_seed_lookup)
    women_result = evaluate_gender(women_train, women_matchup_features, config, "W", seed_baseline_lookup=women_seed_lookup)

    summary = pd.concat([men_result["summary"], women_result["summary"]], ignore_index=True)
    folds = pd.concat([men_result["fold_metrics"], women_result["fold_metrics"]], ignore_index=True)
    pseudo_summary, pseudo_details = summarize_pseudo_stage2({"M": men_result, "W": women_result}, config.name)
    if not pseudo_summary.empty:
        summary = pd.concat([summary, pseudo_summary], ignore_index=True)
        pseudo_details.to_csv(output_dir / f"{config.name}_pseudo_stage2.csv", index=False)

    blended_scores = summary[summary["model"] == "blend_calibrated"][["gender", "logloss", "brier"]].copy()
    if config.use_meta_stack:
        weights = np.array([men_result.get("n_oof", 1), women_result.get("n_oof", 1)], dtype="float64")
        combined_logloss = float(np.average(blended_scores["logloss"], weights=weights))
        combined_brier = float(np.average(blended_scores["brier"], weights=weights))
    else:
        combined_logloss = float(blended_scores["logloss"].mean())
        combined_brier = float(blended_scores["brier"].mean())
    combined_row = pd.DataFrame(
        [
            {
                "experiment": config.name,
                "gender": "ALL",
                "model": "blend_calibrated",
                "logloss": combined_logloss,
                "brier": combined_brier,
                "weight": 1.0,
                "n_features": summary["n_features"].max(),
            }
        ]
    )
    summary = pd.concat([summary, combined_row], ignore_index=True)

    if write_stage2_submission:
        stage2_matchups = parse_submission(inputs["stage2"])
        men_stage2 = stage2_matchups[stage2_matchups["Gender"] == "M"].copy()
        women_stage2 = stage2_matchups[stage2_matchups["Gender"] == "W"].copy()
        men_submission = predict_matchups(
            men_stage2,
            men_team_features,
            men_result,
            team_feature_cols,
            config.use_matchup_interactions,
            direct_matchup_features_df=men_direct_matchup_features,
            use_seed_matchup_prior=config.use_seed_matchup_prior,
            use_matchup_probability_features=config.use_matchup_probability_features,
            use_absolute_matchup_diffs=config.use_absolute_matchup_diffs,
            use_metastack_features=config.use_metastack_features,
            use_market_style_features=config.use_market_style_features,
        )
        women_submission = predict_matchups(
            women_stage2,
            women_team_features,
            women_result,
            team_feature_cols,
            config.use_matchup_interactions,
            direct_matchup_features_df=women_direct_matchup_features,
            use_seed_matchup_prior=config.use_seed_matchup_prior,
            use_matchup_probability_features=config.use_matchup_probability_features,
            use_absolute_matchup_diffs=config.use_absolute_matchup_diffs,
            use_metastack_features=config.use_metastack_features,
            use_market_style_features=config.use_market_style_features,
        )
        submission = pd.concat([men_submission, women_submission], ignore_index=True).sort_values("ID")
        submission_path = output_dir / f"submission_stage2_{config.name}.csv"
        submission.to_csv(submission_path, index=False)

    return summary, folds, {"M": men_result, "W": women_result}


def run_hybrid_experiment(
    name: str,
    men_config: ExperimentConfig,
    women_config: ExperimentConfig,
    inputs: dict[str, pd.DataFrame],
    output_dir: Path,
    write_stage2_submission: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    men_team_cols = get_team_feature_columns(men_config)
    women_team_cols = get_team_feature_columns(women_config)
    men_seasons = sorted(set(inputs["m_tour"]["Season"].unique()).union(inputs["stage2"]["ID"].str.split("_").str[0].astype(int).unique()))
    women_seasons = sorted(set(inputs["w_tour"]["Season"].unique()).union(inputs["stage2"]["ID"].str.split("_").str[0].astype(int).unique()))

    men_team_features = build_team_features(
        inputs["m_reg"],
        inputs["m_det"],
        inputs["m_seeds"],
        inputs["m_conf"],
        recent_n_games=men_config.recent_n_games,
        config=men_config,
        tourney_df=inputs["m_tour"],
        coaches_df=inputs["m_coaches"],
        massey_df=inputs["massey"],
        elo_k_override=men_config.elo_k_men,
    )
    women_team_features = build_team_features(
        inputs["w_reg"],
        inputs["w_det"],
        inputs["w_seeds"],
        inputs["w_conf"],
        recent_n_games=women_config.recent_n_games,
        config=women_config,
        tourney_df=inputs["w_tour"],
        massey_df=None,
        elo_k_override=women_config.elo_k_women,
    )

    men_direct_matchup_features = build_direct_matchup_features(
        men_seasons,
        inputs["m_tour"],
        inputs["m_seeds"],
        include_h2h=men_config.use_h2h_features,
        include_seed_matchup_prior=men_config.use_seed_matchup_prior,
        regular_season_games=inputs["m_reg"],
        include_regular_h2h=men_config.use_regular_h2h_features,
    )
    women_direct_matchup_features = build_direct_matchup_features(
        women_seasons,
        inputs["w_tour"],
        inputs["w_seeds"],
        include_h2h=women_config.use_h2h_features,
        include_seed_matchup_prior=women_config.use_seed_matchup_prior,
        regular_season_games=inputs["w_reg"],
        include_regular_h2h=women_config.use_regular_h2h_features,
    )

    men_train, men_matchup_cols = build_training_data(
        inputs["m_tour"],
        men_team_features,
        men_team_cols,
        men_config.use_matchup_interactions,
        direct_matchup_features_df=men_direct_matchup_features,
        use_seed_matchup_prior=men_config.use_seed_matchup_prior,
        use_matchup_probability_features=men_config.use_matchup_probability_features,
        use_absolute_matchup_diffs=men_config.use_absolute_matchup_diffs,
        use_metastack_features=men_config.use_metastack_features,
        use_market_style_features=men_config.use_market_style_features,
    )
    women_train, women_matchup_cols = build_training_data(
        inputs["w_tour"],
        women_team_features,
        women_team_cols,
        women_config.use_matchup_interactions,
        direct_matchup_features_df=women_direct_matchup_features,
        use_seed_matchup_prior=women_config.use_seed_matchup_prior,
        use_matchup_probability_features=women_config.use_matchup_probability_features,
        use_absolute_matchup_diffs=women_config.use_absolute_matchup_diffs,
        use_metastack_features=women_config.use_metastack_features,
        use_market_style_features=women_config.use_market_style_features,
    )

    # Build seed baseline lookups if needed
    men_seed_lookup = build_seed_baseline_lookup(inputs["m_tour"], inputs["m_seeds"]) if men_config.use_seed_baseline_blend else None
    women_seed_lookup = build_seed_baseline_lookup(inputs["w_tour"], inputs["w_seeds"]) if women_config.use_seed_baseline_blend else None

    men_result = evaluate_gender(men_train, men_matchup_cols, men_config, "M", seed_baseline_lookup=men_seed_lookup)
    women_result = evaluate_gender(women_train, women_matchup_cols, women_config, "W", seed_baseline_lookup=women_seed_lookup)

    summary = pd.concat([men_result["summary"], women_result["summary"]], ignore_index=True)
    folds = pd.concat([men_result["fold_metrics"], women_result["fold_metrics"]], ignore_index=True)
    summary["experiment"] = name
    folds["experiment"] = name
    pseudo_summary, pseudo_details = summarize_pseudo_stage2({"M": men_result, "W": women_result}, name)
    if not pseudo_summary.empty:
        summary = pd.concat([summary, pseudo_summary], ignore_index=True)
        pseudo_details.to_csv(output_dir / f"{name}_pseudo_stage2.csv", index=False)

    blended_scores = summary[summary["model"] == "blend_calibrated"][["gender", "logloss", "brier"]].copy()
    if men_config.use_meta_stack or women_config.use_meta_stack:
        weights = np.array([men_result.get("n_oof", 1), women_result.get("n_oof", 1)], dtype="float64")
        combined_logloss = float(np.average(blended_scores["logloss"], weights=weights))
        combined_brier = float(np.average(blended_scores["brier"], weights=weights))
    else:
        combined_logloss = float(blended_scores["logloss"].mean())
        combined_brier = float(blended_scores["brier"].mean())
    summary = pd.concat(
        [
            summary,
            pd.DataFrame(
                [
                    {
                        "experiment": name,
                        "gender": "ALL",
                        "model": "blend_calibrated",
                        "logloss": combined_logloss,
                        "brier": combined_brier,
                        "weight": 1.0,
                        "n_features": max(
                            men_result["summary"]["n_features"].max(),
                            women_result["summary"]["n_features"].max(),
                        ),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    if write_stage2_submission:
        stage2_matchups = parse_submission(inputs["stage2"])
        men_stage2 = stage2_matchups[stage2_matchups["Gender"] == "M"].copy()
        women_stage2 = stage2_matchups[stage2_matchups["Gender"] == "W"].copy()
        men_submission = predict_matchups(
            men_stage2,
            men_team_features,
            men_result,
            men_team_cols,
            men_config.use_matchup_interactions,
            direct_matchup_features_df=men_direct_matchup_features,
            use_seed_matchup_prior=men_config.use_seed_matchup_prior,
            use_matchup_probability_features=men_config.use_matchup_probability_features,
            use_absolute_matchup_diffs=men_config.use_absolute_matchup_diffs,
            use_metastack_features=men_config.use_metastack_features,
            use_market_style_features=men_config.use_market_style_features,
        )
        women_submission = predict_matchups(
            women_stage2,
            women_team_features,
            women_result,
            women_team_cols,
            women_config.use_matchup_interactions,
            direct_matchup_features_df=women_direct_matchup_features,
            use_seed_matchup_prior=women_config.use_seed_matchup_prior,
            use_matchup_probability_features=women_config.use_matchup_probability_features,
            use_absolute_matchup_diffs=women_config.use_absolute_matchup_diffs,
            use_metastack_features=women_config.use_metastack_features,
            use_market_style_features=women_config.use_market_style_features,
        )
        submission = pd.concat([men_submission, women_submission], ignore_index=True).sort_values("ID")
        submission.to_csv(output_dir / f"submission_stage2_{name}.csv", index=False)

    summary.to_csv(output_dir / f"{name}_summary.csv", index=False)
    return summary, folds


def experiment_suite() -> list[ExperimentConfig]:
    return [
        ExperimentConfig(name="baseline_lgb_cat_lr"),
        ExperimentConfig(
            name="baseline_tuned_fast8",
            recent_n_games=8,
            n_estimators=250,
            lgb_num_leaves=15,
            lgb_min_child_samples=20,
            cat_depth=5,
            lr_c=1.0,
        ),
        ExperimentConfig(
            name="baseline_structural_fast8",
            recent_n_games=8,
            n_estimators=250,
            lgb_num_leaves=15,
            lgb_min_child_samples=20,
            cat_depth=5,
            lr_c=1.0,
            use_tourney_features=True,
            use_h2h_features=True,
            use_seed_matchup_prior=True,
            recency_decay=0.8,
        ),
        ExperimentConfig(
            name="baseline_matchup_probs_fast8",
            recent_n_games=8,
            n_estimators=250,
            lgb_num_leaves=15,
            lgb_min_child_samples=20,
            cat_depth=5,
            lr_c=1.0,
            use_matchup_probability_features=True,
        ),
        ExperimentConfig(
            name="baseline_market_style_fast8",
            recent_n_games=8,
            n_estimators=250,
            lgb_num_leaves=15,
            lgb_min_child_samples=20,
            cat_depth=5,
            lr_c=1.0,
            use_matchup_probability_features=True,
            use_market_style_features=True,
            use_tourney_features=True,
        ),
        ExperimentConfig(
            name="advanced_features",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
        ),
        ExperimentConfig(
            name="advanced_matchup_probs",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            use_matchup_probability_features=True,
        ),
        ExperimentConfig(
            name="advanced_market_style",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            use_matchup_probability_features=True,
            use_market_style_features=True,
            use_tourney_features=True,
        ),
        ExperimentConfig(
            name="advanced_structural",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            use_tourney_features=True,
            use_h2h_features=True,
            use_seed_matchup_prior=True,
            use_coach_features=True,
            recency_decay=0.8,
        ),
        ExperimentConfig(
            name="advanced_plus_hgb_conf",
            use_advanced_features=True,
            use_conference_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            use_hist_gbm=True,
        ),
        ExperimentConfig(
            name="metastack_reference",
            use_advanced_features=True,
            use_conference_features=True,
            include_massey_details=True,
            use_tourney_features=True,
            use_seed_matchup_prior=True,
            use_coach_features=True,
            use_metastack_features=True,
            use_meta_stack=True,
            use_regular_h2h_features=True,
            use_absolute_matchup_diffs=True,
            use_catboost_model=False,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            val_seasons=(2019, 2020, 2021, 2022, 2023, 2024, 2025),
            pseudo_s2_holdout_seasons=(2022, 2023, 2024, 2025),
        ),
        # Men config with Optuna params + decay (like the 0.1471 public notebook)
        ExperimentConfig(
            name="advanced_features_optuna",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
        ),
        # Women-focused advanced configs (Massey cols = NaN for women, LGBM handles gracefully)
        ExperimentConfig(
            name="w_advanced",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            recent_n_games=8,
            n_estimators=300,
            lgb_num_leaves=20,
            lgb_min_child_samples=15,
            cat_depth=5,
            lr_c=1.0,
        ),
        ExperimentConfig(
            name="w_advanced_conf",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            use_conference_features=True,
            recent_n_games=8,
            n_estimators=300,
            lgb_num_leaves=20,
            lgb_min_child_samples=15,
            cat_depth=5,
            lr_c=1.0,
        ),
        ExperimentConfig(
            name="w_advanced_tourney",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            use_conference_features=True,
            use_tourney_features=True,
            recent_n_games=8,
            n_estimators=300,
            lgb_num_leaves=20,
            lgb_min_child_samples=15,
            cat_depth=5,
            lr_c=1.0,
        ),
        ExperimentConfig(
            name="w_advanced_leaves31",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            use_conference_features=True,
            recent_n_games=8,
            n_estimators=350,
            lgb_num_leaves=31,
            lgb_min_child_samples=20,
            cat_depth=6,
            lr_c=1.0,
        ),
        ExperimentConfig(
            name="w_advanced_structural",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            use_conference_features=True,
            use_tourney_features=True,
            use_h2h_features=True,
            use_seed_matchup_prior=True,
            recent_n_games=8,
            n_estimators=300,
            lgb_num_leaves=20,
            lgb_min_child_samples=15,
            cat_depth=5,
            lr_c=1.0,
        ),
        # Women configs: advanced features without Massey noise, stronger regularization
        ExperimentConfig(
            name="w_nomassey_reg",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            use_conference_features=True,
            use_tourney_features=True,
            recent_n_games=8,
            n_estimators=250,
            lgb_num_leaves=12,
            lgb_min_child_samples=25,
            cat_depth=4,
            lr_c=0.5,
            drop_features=(
                "T1_MasseyMean", "T2_MasseyMean",
                "T1_MasseyStd", "T2_MasseyStd",
                "T1_MasseyBest", "T2_MasseyBest",
                "T1_MasseyCount", "T2_MasseyCount",
                "T1_CoachTWR", "T2_CoachTWR",
                "Diff_MasseyMean", "Diff_MasseyStd",
            ),
        ),
        ExperimentConfig(
            name="w_nomassey_tourney",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            use_conference_features=True,
            use_tourney_features=True,
            use_seed_matchup_prior=True,
            recent_n_games=8,
            n_estimators=250,
            lgb_num_leaves=15,
            lgb_min_child_samples=20,
            cat_depth=5,
            lr_c=0.7,
            drop_features=(
                "T1_MasseyMean", "T2_MasseyMean",
                "T1_MasseyStd", "T2_MasseyStd",
                "T1_MasseyBest", "T2_MasseyBest",
                "T1_MasseyCount", "T2_MasseyCount",
                "T1_CoachTWR", "T2_CoachTWR",
                "Diff_MasseyMean", "Diff_MasseyStd",
            ),
        ),
        # Symmetric augmentation on advanced+optuna (best men config)
        ExperimentConfig(
            name="advanced_sym_aug",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
        ),
        # Symmetric augmentation on baseline (best women config)
        ExperimentConfig(
            name="baseline_sym_aug",
            use_symmetric_augmentation=True,
        ),
        # 1st-place (modeh7) ideas: GLM Quality feature + spline calibration
        ExperimentConfig(
            name="advanced_sym_aug_glm",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
        ),
        ExperimentConfig(
            name="baseline_sym_aug_glm",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
        ),
        ExperimentConfig(
            name="advanced_sym_aug_spline",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_spline_calibration=True,
        ),
        ExperimentConfig(
            name="advanced_sym_aug_glm_spline",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_spline_calibration=True,
        ),
        # NOTE: tested & failed — kept for reference but not default:
        # - shadow_selection: 48→5 features, M degrades 0.5330→0.5397
        # - longshot_correction alpha 0.85/0.90/0.95: all worse (isotonic already handles calibration)
        # - elo_k_men/women 25/15 and 30/15: marginally worse
        # - spline_calibration: ALL 0.4874 vs isotonic 0.4754 — much worse
        # - spline + glm: ALL 0.4851 — spline still hurts even with glm

        # ===== Experimentos de novas features (2026-03-16) =====

        # Feature 1 — SOS (SOSNetRating): média do NetRating dos oponentes (já computada, exposta como feature)
        # M: advanced_sym_aug_glm base + use_sos_net_rating
        ExperimentConfig(
            name="advanced_sym_aug_glm_sos",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_sos_net_rating=True,
        ),
        # W: baseline_sym_aug_glm base + use_sos_net_rating
        ExperimentConfig(
            name="baseline_sym_aug_glm_sos",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_sos_net_rating=True,
        ),

        # Feature 2 — Tournament Experience: TourneyApps, TourneyWPG, DeepRunRate, AvgHistSeed (seasons anteriores)
        # M: advanced_sym_aug_glm_sos + use_tourney_features (acumula se SOS ajudou)
        ExperimentConfig(
            name="advanced_sym_aug_glm_sos_exp",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_sos_net_rating=True,
            use_tourney_features=True,
        ),
        # M: advanced_sym_aug_glm + use_tourney_features APENAS (sem SOS extra, teste isolado)
        ExperimentConfig(
            name="advanced_sym_aug_glm_exp",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_tourney_features=True,
        ),

        # Feature 3 — Four Factors recentes (últimos N jogos): RecentFF_eFG, RecentFF_TOVpct, etc.
        # M: advanced_sym_aug_glm base + use_recent_four_factors
        ExperimentConfig(
            name="advanced_sym_aug_glm_rff",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
        ),
        # W: baseline_sym_aug_glm base + use_recent_four_factors
        ExperimentConfig(
            name="baseline_sym_aug_glm_rff",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
        ),

        # ===== Estratégias invasivas (2026-03-16/17) =====

        # LOSO: Leave-One-Season-Out CV — cada season é um fold
        ExperimentConfig(
            name="advanced_sym_aug_glm_loso",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_loso=True,
        ),
        ExperimentConfig(
            name="baseline_sym_aug_glm_loso",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_loso=True,
        ),

        # Margin regression: LGB regressor para margem de pontos + blend com classificadores
        ExperimentConfig(
            name="advanced_sym_aug_glm_margin",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_margin_regression=True,
            margin_lgb_n_estimators=416,
            margin_lgb_lr=0.0239,
        ),
        ExperimentConfig(
            name="baseline_sym_aug_glm_margin",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_margin_regression=True,
            margin_lgb_n_estimators=416,
            margin_lgb_lr=0.0239,
        ),

        # Combo: RFF + margin regression (best W + margin)
        ExperimentConfig(
            name="baseline_sym_aug_glm_rff_margin",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_margin_regression=True,
            margin_lgb_n_estimators=416,
            margin_lgb_lr=0.0239,
        ),

        # W RFF + LOSO combo
        ExperimentConfig(
            name="baseline_sym_aug_glm_rff_loso",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
        ),

        # LOSO + RFF combo (M best + LOSO)
        ExperimentConfig(
            name="advanced_sym_aug_glm_rff_loso",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
        ),

        # === TUNING EXPERIMENTS ===

        # scipy-optimized weights on best M config
        ExperimentConfig(
            name="advanced_sym_aug_glm_rff_loso_scipy",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_scipy_weights=True,
        ),

        # scipy-optimized weights on best W config
        ExperimentConfig(
            name="baseline_sym_aug_glm_rff_loso_scipy",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_scipy_weights=True,
        ),

        # Seed baseline blend (85/15) on best M config
        ExperimentConfig(
            name="advanced_sym_aug_glm_rff_loso_seedblend",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.15,
        ),

        # Seed baseline blend on best W config
        ExperimentConfig(
            name="baseline_sym_aug_glm_rff_loso_seedblend",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.15,
        ),

        # K=100 Elo (Raddar-style aggressive Elo)
        ExperimentConfig(
            name="advanced_sym_aug_glm_rff_loso_k100",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            elo_k_men=100.0,
            elo_k_women=100.0,
        ),

        # K=50 Elo (intermediate test)
        ExperimentConfig(
            name="advanced_sym_aug_glm_rff_loso_k50",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            elo_k_men=50.0,
            elo_k_women=50.0,
        ),

        # scipy weights + seed blend combo
        ExperimentConfig(
            name="advanced_sym_aug_glm_rff_loso_scipy_seedblend",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_scipy_weights=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.15,
        ),

        # Mixup augmentation on best M config
        ExperimentConfig(
            name="advanced_sym_aug_glm_rff_loso_mixup",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_mixup=True,
            mixup_alpha=0.2,
        ),

        # Mixup on best W config
        ExperimentConfig(
            name="baseline_sym_aug_glm_rff_loso_mixup",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_mixup=True,
            mixup_alpha=0.2,
        ),

        # scipy weights + seed blend for W (best W combo)
        ExperimentConfig(
            name="baseline_sym_aug_glm_rff_loso_scipy_seedblend",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_scipy_weights=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.15,
        ),

        # Seed blend with lower weight (5%)
        ExperimentConfig(
            name="advanced_sym_aug_glm_rff_loso_seedblend05",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.05,
        ),

        # === NEW FEATURE EXPLORATION ===

        # PythResidual: measures overperformance vs Pythagorean expectation
        ExperimentConfig(
            name="advanced_seedblend_pythresidual",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.15,
            use_pyth_residual=True,
        ),

        # W baseline + PythResidual
        ExperimentConfig(
            name="baseline_seedblend_pythresidual",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.15,
            use_pyth_residual=True,
        ),

        # AdjNetRatingKP: opponent-adjusted efficiency (KenPom-style)
        ExperimentConfig(
            name="advanced_seedblend_adjeff",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.15,
            use_adj_efficiency=True,
        ),

        # W baseline + AdjNetRatingKP
        ExperimentConfig(
            name="baseline_seedblend_adjeff",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.15,
            use_adj_efficiency=True,
        ),

        # Conference features for M
        ExperimentConfig(
            name="advanced_seedblend_conf",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            use_conference_features=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.15,
        ),

        # Individual Massey systems (POM, SAG) as direct features for M
        ExperimentConfig(
            name="advanced_seedblend_massey_indiv",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.15,
            use_massey_individual=True,
            massey_top_systems=("POM", "SAG"),
        ),

        # Kitchen sink for M: PythResidual + AdjEff + Conf + Massey individual
        ExperimentConfig(
            name="advanced_seedblend_kitchen",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            use_conference_features=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.15,
            use_pyth_residual=True,
            use_adj_efficiency=True,
            use_massey_individual=True,
            massey_top_systems=("POM", "SAG"),
        ),

        # Scipy weights + seedblend for W (best blend optimizer)
        ExperimentConfig(
            name="baseline_seedblend_scipy",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.15,
            use_scipy_weights=True,
        ),

        # === SEED BLEND WEIGHT GRID SEARCH ===
        ExperimentConfig(
            name="advanced_seedblend10",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.10,
        ),
        ExperimentConfig(
            name="advanced_seedblend20",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.20,
        ),
        ExperimentConfig(
            name="baseline_seedblend10",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.10,
        ),
        ExperimentConfig(
            name="baseline_seedblend20",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.20,
        ),

        # Scipy + seedblend weight variants for W
        ExperimentConfig(
            name="baseline_scipy_seedblend10",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.10,
            use_scipy_weights=True,
        ),
        ExperimentConfig(
            name="baseline_scipy_seedblend20",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.20,
            use_scipy_weights=True,
        ),

        # --- Overnight 18/03: seedblend 25% e 30% ---
        ExperimentConfig(
            name="advanced_seedblend25",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.25,
        ),
        ExperimentConfig(
            name="advanced_seedblend30",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.30,
        ),
        ExperimentConfig(
            name="baseline_scipy_seedblend25",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.25,
            use_scipy_weights=True,
        ),
        ExperimentConfig(
            name="baseline_scipy_seedblend30",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.30,
            use_scipy_weights=True,
        ),

        # --- Overnight 18/03: scipy optimizer para M ---
        ExperimentConfig(
            name="advanced_scipy_seedblend25",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.25,
            use_scipy_weights=True,
        ),
        ExperimentConfig(
            name="advanced_scipy_seedblend20",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.20,
            use_scipy_weights=True,
        ),

        # --- Overnight 18/03: Tier 2 — XGBoost como 4º modelo ---
        ExperimentConfig(
            name="advanced_seedblend25_xgb",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.25,
            use_xgb_model=True,
        ),
        ExperimentConfig(
            name="baseline_scipy_seedblend25_xgb",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.25,
            use_scipy_weights=True,
            use_xgb_model=True,
        ),

        # --- Overnight 18/03: Tier 2B — Shadow feature selection ---
        ExperimentConfig(
            name="advanced_seedblend25_shadow",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.25,
            use_shadow_selection=True,
        ),

        # --- Overnight 18/03: Tier 2C — Meta-stack ---
        ExperimentConfig(
            name="advanced_seedblend25_metastack",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.25,
            use_meta_stack=True,
            val_seasons=(2019, 2021, 2022, 2023, 2024, 2025),
        ),

        # --- Overnight 18/03: Tier 3B — Conference features ---
        ExperimentConfig(
            name="advanced_seedblend25_conf",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            use_conference_features=True,
            n_estimators=416,
            lgb_learning_rate=0.0239,
            lgb_num_leaves=18,
            lgb_min_child_samples=29,
            lgb_subsample=0.882,
            lgb_colsample_bytree=0.838,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.25,
        ),
        ExperimentConfig(
            name="baseline_scipy_seedblend25_conf",
            use_conference_features=True,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.25,
            use_scipy_weights=True,
        ),

        # --- Overnight 19/03: Optuna params + scipy + seedblend25 ---
        ExperimentConfig(
            name="advanced_optuna_scipy_sb25",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=230,
            lgb_learning_rate=0.0963,
            lgb_num_leaves=33,
            lgb_min_child_samples=58,
            lgb_subsample=0.939,
            lgb_colsample_bytree=0.780,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.25,
            use_scipy_weights=True,
        ),

        # --- Brier-optimized variants 19/03 ---
        ExperimentConfig(
            name="advanced_optuna_brier_sb25",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=230,
            lgb_learning_rate=0.0963,
            lgb_num_leaves=33,
            lgb_min_child_samples=58,
            lgb_subsample=0.939,
            lgb_colsample_bytree=0.780,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.25,
            use_scipy_weights=True,
            use_brier_scipy=True,
        ),
        ExperimentConfig(
            name="baseline_brier_sb25",
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.25,
            use_scipy_weights=True,
            use_brier_scipy=True,
        ),

        # --- Combos 19/03 manhã ---
        # Combo A: Optuna + scipy + seedblend 30%
        ExperimentConfig(
            name="advanced_optuna_scipy_sb30",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=230,
            lgb_learning_rate=0.0963,
            lgb_num_leaves=33,
            lgb_min_child_samples=58,
            lgb_subsample=0.939,
            lgb_colsample_bytree=0.780,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.30,
            use_scipy_weights=True,
        ),
        # Combo B: Optuna + scipy + seedblend 25% + XGB
        ExperimentConfig(
            name="advanced_optuna_scipy_sb25_xgb",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            n_estimators=230,
            lgb_learning_rate=0.0963,
            lgb_num_leaves=33,
            lgb_min_child_samples=58,
            lgb_subsample=0.939,
            lgb_colsample_bytree=0.780,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.25,
            use_scipy_weights=True,
            use_xgb_model=True,
        ),
        # Combo C: Optuna + scipy + seedblend 25% + conference
        ExperimentConfig(
            name="advanced_optuna_scipy_sb25_conf",
            use_advanced_features=True,
            include_massey_details=True,
            use_matchup_interactions=True,
            use_conference_features=True,
            n_estimators=230,
            lgb_learning_rate=0.0963,
            lgb_num_leaves=33,
            lgb_min_child_samples=58,
            lgb_subsample=0.939,
            lgb_colsample_bytree=0.780,
            recency_decay_men=0.90,
            recency_decay_women=0.93,
            use_symmetric_augmentation=True,
            use_glm_quality=True,
            use_recent_four_factors=True,
            use_loso=True,
            use_seed_baseline_blend=True,
            seed_baseline_weight=0.25,
            use_scipy_weights=True,
        ),
    ]


def _prepare_optuna_data(
    inputs: dict[str, pd.DataFrame],
    base_config: ExperimentConfig,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, "GroupKFold"]:
    """Prepare training data and splitter for Optuna tuning."""
    team_feature_cols = get_team_feature_columns(base_config)
    men_seasons = sorted(
        set(inputs["m_tour"]["Season"].unique()).union(
            inputs["stage2"]["ID"].str.split("_").str[0].astype(int).unique()
        )
    )
    men_team_features = build_team_features(
        inputs["m_reg"], inputs["m_det"], inputs["m_seeds"], inputs["m_conf"],
        recent_n_games=base_config.recent_n_games, config=base_config,
        tourney_df=inputs["m_tour"], coaches_df=inputs["m_coaches"], massey_df=inputs["massey"],
    )
    men_direct_matchup = build_direct_matchup_features(
        men_seasons, inputs["m_tour"], inputs["m_seeds"],
        include_h2h=base_config.use_h2h_features,
        include_seed_matchup_prior=base_config.use_seed_matchup_prior,
        regular_season_games=inputs["m_reg"],
        include_regular_h2h=base_config.use_regular_h2h_features,
    )
    men_train, matchup_cols = build_training_data(
        inputs["m_tour"], men_team_features, team_feature_cols,
        base_config.use_matchup_interactions,
        direct_matchup_features_df=men_direct_matchup,
        use_seed_matchup_prior=base_config.use_seed_matchup_prior,
        use_matchup_probability_features=base_config.use_matchup_probability_features,
        use_absolute_matchup_diffs=base_config.use_absolute_matchup_diffs,
        use_metastack_features=base_config.use_metastack_features,
        use_market_style_features=base_config.use_market_style_features,
    )

    feature_cols = select_feature_columns(men_train, matchup_cols, base_config)
    x = men_train[feature_cols]
    y = men_train["Target"].to_numpy()
    groups = men_train["Season"].to_numpy()
    n_splits = len(np.unique(groups)) if base_config.use_loso else base_config.n_splits
    splitter = GroupKFold(n_splits=n_splits)
    return x, y, groups, splitter


def run_optuna_men(
    inputs: dict[str, pd.DataFrame],
    output_dir: Path,
    n_trials: int = 60,
    base_config_name: str = BEST_MEN_CONFIG_NAME,
) -> ExperimentConfig:
    """Tune LightGBM hyperparameters for men using Optuna (LOSO-aware, with sym aug)."""
    if not HAS_OPTUNA:
        raise SystemExit("optuna not installed — run: pip install optuna")

    config_lookup = {c.name: c for c in experiment_suite()}
    base_config = config_lookup[base_config_name]
    x, y, groups, splitter = _prepare_optuna_data(inputs, base_config)

    use_sym_aug = base_config.use_symmetric_augmentation
    decay = select_recency_decay(base_config, "M")

    def objective(trial: "optuna.Trial") -> float:
        lr = trial.suggest_float("learning_rate", 0.005, 0.10, log=True)
        num_leaves = trial.suggest_int("num_leaves", 10, 63)
        min_child = trial.suggest_int("min_child_samples", 5, 60)
        n_est = trial.suggest_int("n_estimators", 150, 800)
        subsample = trial.suggest_float("subsample", 0.60, 0.98)
        colsample = trial.suggest_float("colsample_bytree", 0.60, 0.98)
        reg_alpha = trial.suggest_float("reg_alpha", 1e-3, 2.0, log=True)
        reg_lambda = trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True)

        oof = np.zeros(len(y))
        for _, (train_idx, valid_idx) in enumerate(splitter.split(x, y, groups)):
            x_train_fold = x.iloc[train_idx]
            y_train_fold = y[train_idx]
            w_train = None
            if decay is not None:
                seasons_train = groups[train_idx]
                w_train = decay ** (seasons_train.max() - seasons_train)
                w_train = w_train / np.mean(w_train)
            if use_sym_aug:
                x_train_fold, y_train_fold, w_train = symmetric_augment(x_train_fold, y_train_fold, w_train)
            model = LGBMClassifier(
                objective="binary", metric="binary_logloss",
                n_estimators=n_est, learning_rate=lr, num_leaves=num_leaves,
                min_child_samples=min_child, subsample=subsample, subsample_freq=1,
                colsample_bytree=colsample, reg_alpha=reg_alpha, reg_lambda=reg_lambda,
                n_jobs=-1, random_state=RANDOM_SEED, verbose=-1,
            )
            model.fit(x_train_fold, y_train_fold, sample_weight=w_train,
                      eval_set=[(x.iloc[valid_idx], y[valid_idx])],
                      callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
            oof[valid_idx] = clip_probs(model.predict_proba(x.iloc[valid_idx])[:, 1])
        return float(log_loss(y, oof))

    n_folds = splitter.n_splits
    print(f"\n=== Optuna: tuning LGB for men ({n_trials} trials, {n_folds}-fold, base={base_config_name}) ===")
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_params
    best_lgb_oof = study.best_value
    print(f"Best LGB OOF (men): {best_lgb_oof:.5f}")
    print(f"Best params: {best}")

    # Save Optuna results
    trials_df = study.trials_dataframe()
    trials_df.to_csv(output_dir / "optuna_men_lgb_trials.csv", index=False)

    # Build tuned config based on best params
    tuned_config = ExperimentConfig(
        name="advanced_features_optuna",
        use_advanced_features=base_config.use_advanced_features,
        include_massey_details=base_config.include_massey_details,
        use_matchup_interactions=base_config.use_matchup_interactions,
        use_conference_features=base_config.use_conference_features,
        use_tourney_features=base_config.use_tourney_features,
        use_h2h_features=base_config.use_h2h_features,
        use_seed_matchup_prior=base_config.use_seed_matchup_prior,
        use_coach_features=base_config.use_coach_features,
        use_matchup_probability_features=base_config.use_matchup_probability_features,
        use_absolute_matchup_diffs=base_config.use_absolute_matchup_diffs,
        use_market_style_features=base_config.use_market_style_features,
        recent_n_games=base_config.recent_n_games,
        n_estimators=best["n_estimators"],
        lgb_learning_rate=best["learning_rate"],
        lgb_num_leaves=best["num_leaves"],
        lgb_min_child_samples=best["min_child_samples"],
        lgb_subsample=best["subsample"],
        lgb_colsample_bytree=best["colsample_bytree"],
        cat_depth=base_config.cat_depth,
        cat_iterations=base_config.cat_iterations,
        cat_learning_rate=base_config.cat_learning_rate,
        cat_l2_leaf_reg=base_config.cat_l2_leaf_reg,
        cat_bagging_temperature=base_config.cat_bagging_temperature,
        cat_random_strength=base_config.cat_random_strength,
        lr_c=base_config.lr_c,
        use_symmetric_augmentation=base_config.use_symmetric_augmentation,
        use_glm_quality=base_config.use_glm_quality,
        use_recent_four_factors=base_config.use_recent_four_factors,
        use_loso=base_config.use_loso,
        recency_decay_men=base_config.recency_decay_men,
        recency_decay_women=base_config.recency_decay_women,
    )
    return tuned_config


def run_optuna_cat_men(
    inputs: dict[str, pd.DataFrame],
    output_dir: Path,
    n_trials: int = 40,
    base_config_name: str = BEST_MEN_CONFIG_NAME,
) -> dict[str, float]:
    """Tune CatBoost hyperparameters for men using Optuna (LOSO-aware, with sym aug)."""
    if not HAS_OPTUNA:
        raise SystemExit("optuna not installed — run: pip install optuna")

    config_lookup = {c.name: c for c in experiment_suite()}
    base_config = config_lookup[base_config_name]
    x, y, groups, splitter = _prepare_optuna_data(inputs, base_config)

    use_sym_aug = base_config.use_symmetric_augmentation
    decay = select_recency_decay(base_config, "M")

    def objective(trial: "optuna.Trial") -> float:
        iterations = trial.suggest_int("iterations", 200, 1000)
        lr = trial.suggest_float("learning_rate", 0.005, 0.10, log=True)
        depth = trial.suggest_int("depth", 3, 8)
        l2_leaf = trial.suggest_float("l2_leaf_reg", 0.5, 20.0, log=True)
        bagging_temp = trial.suggest_float("bagging_temperature", 0.0, 3.0)
        random_str = trial.suggest_float("random_strength", 0.0, 3.0)

        oof = np.zeros(len(y))
        for _, (train_idx, valid_idx) in enumerate(splitter.split(x, y, groups)):
            x_train_fold = x.iloc[train_idx]
            y_train_fold = y[train_idx]
            w_train = None
            if decay is not None:
                seasons_train = groups[train_idx]
                w_train = decay ** (seasons_train.max() - seasons_train)
                w_train = w_train / np.mean(w_train)
            if use_sym_aug:
                x_train_fold, y_train_fold, w_train = symmetric_augment(x_train_fold, y_train_fold, w_train)
            model = CatBoostClassifier(
                iterations=iterations, learning_rate=lr, depth=depth,
                l2_leaf_reg=l2_leaf, bagging_temperature=bagging_temp,
                random_strength=random_str,
                loss_function="Logloss", eval_metric="Logloss",
                random_seed=RANDOM_SEED, verbose=False,
            )
            x_train_np = x_train_fold.values if hasattr(x_train_fold, "values") else x_train_fold
            model.fit(x_train_np, y_train_fold, sample_weight=w_train)
            oof[valid_idx] = clip_probs(model.predict_proba(x.iloc[valid_idx])[:, 1])
        return float(log_loss(y, oof))

    n_folds = splitter.n_splits
    print(f"\n=== Optuna: tuning CatBoost for men ({n_trials} trials, {n_folds}-fold, base={base_config_name}) ===")
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_params
    best_cat_oof = study.best_value
    print(f"Best CatBoost OOF (men): {best_cat_oof:.5f}")
    print(f"Best params: {best}")

    trials_df = study.trials_dataframe()
    trials_df.to_csv(output_dir / "optuna_men_cat_trials.csv", index=False)
    return best


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark NCAA models and feature sets.")
    parser.add_argument("--data-dir", default="data", help="Directory with Kaggle CSV files.")
    parser.add_argument("--output-dir", default="artifacts", help="Directory for summaries and submissions.")
    parser.add_argument("--skip-submission", action="store_true", help="Do not write stage2 submissions.")
    parser.add_argument("--only", nargs="*", help="Run only the named experiment(s), including hybrid_m_advanced_w_baseline.")
    parser.add_argument("--hybrid-women", default=None, metavar="CONFIG_NAME",
                        help="Run a custom hybrid using BEST_MEN_CONFIG + specified women config.")
    parser.add_argument("--hybrid-men", default=None, metavar="CONFIG_NAME",
                        help="Override BEST_MEN_CONFIG for --hybrid-women hybrid.")
    parser.add_argument("--women-search", action="store_true",
                        help="Run all w_* configs, pick the best W log-loss, and auto-create the best hybrid.")
    parser.add_argument("--optuna-men", action="store_true",
                        help="Tune LightGBM hyperparameters for men with Optuna, then run the best hybrid.")
    parser.add_argument("--optuna-cat", action="store_true",
                        help="Tune CatBoost hyperparameters for men with Optuna.")
    parser.add_argument("--optuna-trials", type=int, default=60,
                        help="Number of Optuna trials (default: 60).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    inputs = load_inputs(data_dir)
    config_lookup = {config.name: config for config in experiment_suite()}
    summaries: list[pd.DataFrame] = []
    folds: list[pd.DataFrame] = []
    best_name = None
    best_score = float("inf")
    best_results: tuple[pd.DataFrame, pd.DataFrame] | None = None

    configs = list(config_lookup.values())
    if args.only:
        requested = set(args.only)
        configs = [config for config in configs if config.name in requested]
        if not configs and HYBRID_EXPERIMENT_NAME not in requested:
            raise SystemExit(f"No matching experiments for: {', '.join(args.only)}")

    for config in configs:
        print(f"\n=== Running experiment: {config.name} ===")
        summary, fold_metrics, _ = run_single_experiment(
            config,
            inputs,
            output_dir=output_dir,
            write_stage2_submission=not args.skip_submission,
        )
        summaries.append(summary)
        folds.append(fold_metrics)
        overall_score = summary[
            (summary["gender"] == "ALL") & (summary["model"] == "blend_calibrated")
        ]["logloss"].iloc[0]
        print(summary.sort_values(["gender", "logloss"]).to_string(index=False))
        if overall_score < best_score:
            best_score = overall_score
            best_name = config.name
            best_results = (summary, fold_metrics)

    should_run_hybrid = not args.only or HYBRID_EXPERIMENT_NAME in set(args.only)
    if should_run_hybrid and not args.hybrid_women and not args.women_search:
        print(f"\n=== Running experiment: {HYBRID_EXPERIMENT_NAME} ===")
        summary, fold_metrics = run_hybrid_experiment(
            HYBRID_EXPERIMENT_NAME,
            men_config=config_lookup[BEST_MEN_CONFIG_NAME],
            women_config=config_lookup[BEST_WOMEN_CONFIG_NAME],
            inputs=inputs,
            output_dir=output_dir,
            write_stage2_submission=not args.skip_submission,
        )
        summaries.append(summary)
        folds.append(fold_metrics)
        overall_score = summary[
            (summary["gender"] == "ALL") & (summary["model"] == "blend_calibrated")
        ]["logloss"].iloc[0]
        print(summary.sort_values(["gender", "logloss"]).to_string(index=False))
        if overall_score < best_score:
            best_score = overall_score
            best_name = HYBRID_EXPERIMENT_NAME
            best_results = (summary, fold_metrics)

    # --hybrid-women: run a one-off hybrid with the specified women config
    if args.hybrid_women:
        if args.hybrid_women not in config_lookup:
            raise SystemExit(f"Unknown config for --hybrid-women: {args.hybrid_women}. Available: {list(config_lookup)}")
        men_config_name = args.hybrid_men if args.hybrid_men else BEST_MEN_CONFIG_NAME
        if men_config_name not in config_lookup:
            raise SystemExit(f"Unknown config for --hybrid-men: {men_config_name}. Available: {list(config_lookup)}")
        hybrid_name = f"hybrid_m_{men_config_name}__w_{args.hybrid_women}"
        print(f"\n=== Running custom hybrid: {hybrid_name} ===")
        summary, fold_metrics = run_hybrid_experiment(
            hybrid_name,
            men_config=config_lookup[men_config_name],
            women_config=config_lookup[args.hybrid_women],
            inputs=inputs,
            output_dir=output_dir,
            write_stage2_submission=not args.skip_submission,
        )
        summaries.append(summary)
        folds.append(fold_metrics)
        overall_score = summary[
            (summary["gender"] == "ALL") & (summary["model"] == "blend_calibrated")
        ]["logloss"].iloc[0]
        print(summary.sort_values(["gender", "logloss"]).to_string(index=False))
        if overall_score < best_score:
            best_score = overall_score
            best_name = hybrid_name
            best_results = (summary, fold_metrics)

    # --women-search: run all w_* configs, find best W logloss, auto-create hybrid
    if args.women_search:
        women_configs = [c for c in config_lookup.values() if c.name.startswith("w_")]
        if not women_configs:
            print("No w_* configs found in experiment_suite().")
        else:
            best_women_name = BEST_WOMEN_CONFIG_NAME
            best_women_w_score = float("inf")
            # First get the baseline W score
            try:
                baseline_summary = pd.read_csv(output_dir / f"best_summary_{BEST_WOMEN_CONFIG_NAME}.csv")
                row = baseline_summary[(baseline_summary["gender"] == "W") & (baseline_summary["model"] == "blend_calibrated")]
                if not row.empty:
                    best_women_w_score = float(row["logloss"].iloc[0])
                    print(f"\nBaseline W logloss ({BEST_WOMEN_CONFIG_NAME}): {best_women_w_score:.5f}")
            except FileNotFoundError:
                pass

            for wcfg in women_configs:
                print(f"\n=== Women search: {wcfg.name} ===")
                summary, fold_metrics, _ = run_single_experiment(
                    wcfg, inputs, output_dir=output_dir, write_stage2_submission=False,
                )
                summaries.append(summary)
                folds.append(fold_metrics)
                w_row = summary[(summary["gender"] == "W") & (summary["model"] == "blend_calibrated")]
                if w_row.empty:
                    continue
                w_score = float(w_row["logloss"].iloc[0])
                print(summary.sort_values(["gender", "logloss"]).to_string(index=False))
                print(f"  W logloss: {w_score:.5f} (best so far: {best_women_w_score:.5f})")
                if w_score < best_women_w_score:
                    best_women_w_score = w_score
                    best_women_name = wcfg.name

            print(f"\n=== Best women config: {best_women_name} (W={best_women_w_score:.5f}) ===")
            if best_women_name != BEST_WOMEN_CONFIG_NAME:
                hybrid_name = f"hybrid_m_{BEST_MEN_CONFIG_NAME}__w_{best_women_name}"
                print(f"=== Running improved hybrid: {hybrid_name} ===")
                summary, fold_metrics = run_hybrid_experiment(
                    hybrid_name,
                    men_config=config_lookup[BEST_MEN_CONFIG_NAME],
                    women_config=config_lookup[best_women_name],
                    inputs=inputs,
                    output_dir=output_dir,
                    write_stage2_submission=not args.skip_submission,
                )
                summaries.append(summary)
                folds.append(fold_metrics)
                overall_score = summary[
                    (summary["gender"] == "ALL") & (summary["model"] == "blend_calibrated")
                ]["logloss"].iloc[0]
                print(summary.sort_values(["gender", "logloss"]).to_string(index=False))
                if overall_score < best_score:
                    best_score = overall_score
                    best_name = hybrid_name
                    best_results = (summary, fold_metrics)
            else:
                print(f"No women config beat baseline ({BEST_WOMEN_CONFIG_NAME}). Keeping current hybrid.")

    # --optuna-cat: tune CatBoost hyperparameters for men
    if args.optuna_cat:
        cat_best = run_optuna_cat_men(inputs, output_dir, n_trials=args.optuna_trials)
        print(f"\nBest CatBoost params: {cat_best}")
        print("Use these in your config: cat_iterations={iterations}, cat_learning_rate={learning_rate}, "
              "cat_depth={depth}, cat_l2_leaf_reg={l2_leaf_reg}, "
              "cat_bagging_temperature={bagging_temperature}, cat_random_strength={random_strength}".format(**cat_best))

    # --optuna-men: tune LGB hyperparameters for men, then run best hybrid
    if args.optuna_men:
        tuned_men_config = run_optuna_men(
            inputs, output_dir, n_trials=args.optuna_trials
        )
        women_config = {c.name: c for c in experiment_suite()}[BEST_WOMEN_CONFIG_NAME]
        hybrid_name = f"hybrid_optuna_m__w_{BEST_WOMEN_CONFIG_NAME}"
        print(f"\n=== Running optimized hybrid: {hybrid_name} ===")
        summary, fold_metrics = run_hybrid_experiment(
            hybrid_name,
            men_config=tuned_men_config,
            women_config=women_config,
            inputs=inputs,
            output_dir=output_dir,
            write_stage2_submission=not args.skip_submission,
        )
        summaries.append(summary)
        folds.append(fold_metrics)
        overall_score = summary[
            (summary["gender"] == "ALL") & (summary["model"] == "blend_calibrated")
        ]["logloss"].iloc[0]
        print(summary.sort_values(["gender", "logloss"]).to_string(index=False))
        print(f"\nOptuna hybrid score: {overall_score:.5f}")
        if overall_score < best_score:
            best_score = overall_score
            best_name = hybrid_name
            best_results = (summary, fold_metrics)

    all_summaries = pd.concat(summaries, ignore_index=True)
    all_folds = pd.concat(folds, ignore_index=True)
    all_summaries.to_csv(output_dir / "experiment_summary.csv", index=False)
    all_folds.to_csv(output_dir / "experiment_fold_metrics.csv", index=False)

    leaderboard = (
        all_summaries[(all_summaries["gender"] == "ALL") & (all_summaries["model"] == "blend_calibrated")]
        .sort_values("logloss")
        .reset_index(drop=True)
    )
    leaderboard.to_csv(output_dir / "experiment_leaderboard.csv", index=False)
    print("\n=== Overall ranking ===")
    print(leaderboard.to_string(index=False))
    print(f"\nBest experiment: {best_name} | logloss={best_score:.5f}")

    if best_results is not None:
        best_results[0].to_csv(output_dir / f"best_summary_{best_name}.csv", index=False)
        best_results[1].to_csv(output_dir / f"best_folds_{best_name}.csv", index=False)


if __name__ == "__main__":
    main()
