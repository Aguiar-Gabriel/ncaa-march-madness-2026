"""Generate goto_conversion submission and blend with our model's submission.

Usage:
    # Generate goto submission from probability tables (after Selection Sunday):
    python generate_goto_blend.py --year 2026 --generate

    # Blend our submission with goto submission:
    python generate_goto_blend.py --blend \
        --our artifacts/submission_stage2_hybrid_m_advanced_sym_aug__w_baseline_sym_aug.csv \
        --goto data/external/submission2026_goto.csv \
        --weight-goto 0.3

    # Full pipeline: generate + blend:
    python generate_goto_blend.py --year 2026 --generate --blend \
        --our artifacts/submission_stage2_hybrid_m_advanced_sym_aug__w_baseline_sym_aug.csv

    # Backtest against 2025 known results:
    python generate_goto_blend.py --backtest-2025
"""
from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import goto_conversion as gc
import numpy as np
import pandas as pd

TEAM_NAME_ALIASES = {
    "queens": "queens nc",
}


def normalize_team_name(name: str) -> str:
    """Collapse punctuation and small spelling variations into one key."""
    normalized = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    normalized = normalized.lower().strip()
    normalized = normalized.replace("&", "")
    normalized = re.sub(r"[`'.]", "", normalized)
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    normalized = re.sub(r"\bst[.]?\b", "saint", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def is_placeholder_team_name(name: str) -> bool:
    return re.fullmatch(r"[wxyz]\d{1,2}", name.strip().lower()) is not None


def load_spelling_map(data_dir: Path, gender: str) -> dict[str, int]:
    """Build normalized team name -> TeamID mapping."""
    prefix = "M" if gender == "M" else "W"
    spellings = pd.read_csv(data_dir / f"{prefix}TeamSpellings.csv", encoding="cp1252")
    mapping: dict[str, int] = {}
    for row in spellings.itertuples(index=False):
        mapping.setdefault(normalize_team_name(row.TeamNameSpelling), int(row.TeamID))
    return mapping


def map_team_name(team_name: str, spelling_map: dict[str, int]) -> int | None:
    normalized = normalize_team_name(team_name)
    normalized = TEAM_NAME_ALIASES.get(normalized, normalized)
    if normalized in spelling_map:
        return spelling_map[normalized]

    # Fallback: exact compact form for stubborn aliases like "saint marys (ca)".
    compact = normalized.replace(" ", "")
    for key, team_id in spelling_map.items():
        if key.replace(" ", "") == compact:
            return team_id
    return None


def load_probability_table(path: Path) -> pd.DataFrame:
    """Load goto_conversion probability table."""
    df = pd.read_csv(path, index_col="player")
    if "Elo_Rating" in df.columns:
        df = df.drop("Elo_Rating", axis=1)
    return df


def goto_h2h(prob_a_win: float, prob_b_win: float) -> float:
    """Convert tournament progression odds to H2H probability using goto_conversion."""
    if prob_a_win <= 0 or prob_b_win <= 0:
        return 0.5
    # Edge case: both probs very close to 0 or 1
    if prob_a_win > 0.999 and prob_b_win > 0.999:
        return 0.5
    try:
        odds_a = 1.0 / prob_a_win
        odds_b = 1.0 / prob_b_win
        inv_odds = [prob_a_win, prob_b_win]
        if sum(inv_odds) < 1.0:
            # Reverse: convert losing odds
            if prob_a_win >= 1.0 or prob_b_win >= 1.0:
                return 0.5
            rev_a = 1.0 / (1.0 - prob_a_win)
            rev_b = 1.0 / (1.0 - prob_b_win)
            rev_probs = gc.goto_conversion([rev_a, rev_b])
            return 1.0 - rev_probs[0]
        else:
            probs = gc.goto_conversion([odds_a, odds_b])
            return probs[0]
    except Exception:
        # Fallback: simple probability ratio
        total = prob_a_win + prob_b_win
        if total > 0:
            return prob_a_win / total
        return 0.5


def compute_h2h_matrix(prob_table: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute all H2H probabilities from a probability table."""
    teams = list(prob_table.index)
    rounds = [c for c in prob_table.columns if c.startswith("rd")]
    h2h: dict[str, dict[str, float]] = {}

    for i, team_a in enumerate(teams):
        h2h[team_a] = {}
        for j, team_b in enumerate(teams):
            if i == j:
                h2h[team_a][team_b] = 0.5
                continue

            # Use the earliest round where both teams could meet
            # For all-vs-all submission, use championship probability ratio
            best_prob = 0.5
            for k in range(len(rounds) - 1):
                rd_curr = rounds[k]
                rd_next = rounds[k + 1] if k + 1 < len(rounds) else None

                reach_a = prob_table.loc[team_a, rd_curr]
                reach_b = prob_table.loc[team_b, rd_curr]

                if rd_next:
                    win_a = prob_table.loc[team_a, rd_next]
                    win_b = prob_table.loc[team_b, rd_next]
                else:
                    win_a = prob_table.loc[team_a, rounds[-1]]
                    win_b = prob_table.loc[team_b, rounds[-1]]

                if reach_a > 0.001 and reach_b > 0.001:
                    cond_a = win_a / reach_a
                    cond_b = win_b / reach_b
                    if cond_a > 0 and cond_b > 0:
                        best_prob = goto_h2h(cond_a, cond_b)
                        break

            h2h[team_a][team_b] = best_prob

    return h2h


def generate_submission(
    year: int,
    data_dir: Path,
    external_dir: Path,
    sample_submission_path: Path,
    output_path: Path,
) -> pd.DataFrame:
    """Generate a full submission from goto_conversion probability tables."""
    men_table = load_probability_table(external_dir / f"mensProbabilitiesTable{year}.csv")
    women_table = load_probability_table(external_dir / f"womensProbabilitiesTable{year}.csv")

    men_spelling = load_spelling_map(data_dir, "M")
    women_spelling = load_spelling_map(data_dir, "W")

    # Map team names to IDs
    men_name_to_id: dict[str, int] = {}
    for team_name in men_table.index:
        team_id = map_team_name(team_name, men_spelling)
        if team_id is not None:
            men_name_to_id[team_name] = team_id
        elif not is_placeholder_team_name(team_name):
            print(f"  WARNING: Could not map men's team '{team_name}' to TeamID")

    women_name_to_id: dict[str, int] = {}
    for team_name in women_table.index:
        team_id = map_team_name(team_name, women_spelling)
        if team_id is not None:
            women_name_to_id[team_name] = team_id
        elif not is_placeholder_team_name(team_name):
            print(f"  WARNING: Could not map women's team '{team_name}' to TeamID")

    print(f"  Mapped {len(men_name_to_id)}/64 men's teams, {len(women_name_to_id)}/64 women's teams")

    # Compute H2H
    print("  Computing men's H2H matrix...")
    men_h2h = compute_h2h_matrix(men_table)
    print("  Computing women's H2H matrix...")
    women_h2h = compute_h2h_matrix(women_table)

    # Build ID -> (team_a_name, team_b_name) lookup
    men_id_to_name = {v: k for k, v in men_name_to_id.items()}
    women_id_to_name = {v: k for k, v in women_name_to_id.items()}

    # Load sample submission
    sample = pd.read_csv(sample_submission_path)
    predictions = []

    for _, row in sample.iterrows():
        parts = row["ID"].split("_")
        season = int(parts[0])
        team1 = int(parts[1])
        team2 = int(parts[2])

        if season != year:
            predictions.append(0.5)
            continue

        is_men = team1 < 3000
        id_to_name = men_id_to_name if is_men else women_id_to_name
        h2h = men_h2h if is_men else women_h2h

        name1 = id_to_name.get(team1)
        name2 = id_to_name.get(team2)

        if name1 and name2 and name1 in h2h and name2 in h2h.get(name1, {}):
            predictions.append(h2h[name1][name2])
        else:
            predictions.append(0.5)

    result = sample.copy()
    result["Pred"] = predictions
    result.to_csv(output_path, index=False)

    non_half = result[result["Pred"] != 0.5]
    print(f"  Generated {len(non_half)} non-0.5 predictions out of {len(result)}")
    print(f"  Pred stats: mean={non_half['Pred'].mean():.4f}, std={non_half['Pred'].std():.4f}")
    print(f"  Saved to {output_path}")
    return result


def blend_submissions(
    our_path: Path,
    goto_path: Path,
    output_path: Path,
    weight_goto: float = 0.70,
    method: str = "prob_mean",
) -> pd.DataFrame:
    """Blend our submission with goto_conversion submission."""
    our = pd.read_csv(our_path)
    goto = pd.read_csv(goto_path)

    merged = our.merge(goto, on="ID", suffixes=("_our", "_goto"))
    p_our = merged["Pred_our"].values
    p_goto = merged["Pred_goto"].values

    # Where goto has 0.5 (no signal), use our prediction
    has_goto_signal = np.abs(p_goto - 0.5) > 0.001

    if method == "logit_mean":
        eps = 1e-4
        logit_our = np.log(np.clip(p_our, eps, 1 - eps) / (1 - np.clip(p_our, eps, 1 - eps)))
        logit_goto = np.log(np.clip(p_goto, eps, 1 - eps) / (1 - np.clip(p_goto, eps, 1 - eps)))
        logit_blend = np.where(
            has_goto_signal,
            (1 - weight_goto) * logit_our + weight_goto * logit_goto,
            logit_our,
        )
        blended = 1.0 / (1.0 + np.exp(-logit_blend))
    elif method == "prob_mean":
        blended = np.where(
            has_goto_signal,
            (1 - weight_goto) * p_our + weight_goto * p_goto,
            p_our,
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    blended = np.clip(blended, 0.025, 0.975)
    result = our.copy()
    result["Pred"] = blended
    result.to_csv(output_path, index=False)

    n_blended = int(has_goto_signal.sum())
    print(f"  Blended {n_blended} matchups (weight_goto={weight_goto}, method={method})")
    print(f"  Saved to {output_path}")

    return result


def backtest_2025(data_dir: Path, external_dir: Path) -> None:
    """Backtest goto_conversion against 2025 tournament results."""
    from sklearn.metrics import brier_score_loss, log_loss

    goto_sub = pd.read_csv(external_dir / "submission2025_goto.csv")
    tourney_m = pd.read_csv(data_dir / "MNCAATourneyCompactResults.csv")
    tourney_w = pd.read_csv(data_dir / "WNCAATourneyCompactResults.csv")

    tourney = pd.concat([tourney_m, tourney_w])
    tourney_2025 = tourney[tourney["Season"] == 2025].copy()
    if tourney_2025.empty:
        print("No 2025 tournament results available yet.")
        return

    tourney_2025["Team1ID"] = tourney_2025[["WTeamID", "LTeamID"]].min(axis=1)
    tourney_2025["Team2ID"] = tourney_2025[["WTeamID", "LTeamID"]].max(axis=1)
    tourney_2025["Target"] = (tourney_2025["WTeamID"] == tourney_2025["Team1ID"]).astype(int)
    tourney_2025["ID"] = tourney_2025.apply(
        lambda r: f"2025_{r['Team1ID']}_{r['Team2ID']}", axis=1
    )

    merged = tourney_2025.merge(goto_sub, on="ID", how="inner")
    if merged.empty:
        print("No matching IDs between goto submission and 2025 results.")
        return

    y_true = merged["Target"].values
    y_pred = np.clip(merged["Pred"].values, 0.025, 0.975)

    ll = log_loss(y_true, y_pred)
    bs = brier_score_loss(y_true, y_pred)
    print(f"  goto_conversion 2025 backtest ({len(merged)} games):")
    print(f"    Log-loss: {ll:.4f}")
    print(f"    Brier:    {bs:.4f}")

    # By gender
    is_men = merged["Team1ID"] < 3000
    if is_men.any():
        ll_m = log_loss(y_true[is_men], y_pred[is_men])
        bs_m = brier_score_loss(y_true[is_men], y_pred[is_men])
        print(f"    Men  ({is_men.sum()} games): log-loss={ll_m:.4f}, brier={bs_m:.4f}")
    if (~is_men).any():
        ll_w = log_loss(y_true[~is_men], y_pred[~is_men])
        bs_w = brier_score_loss(y_true[~is_men], y_pred[~is_men])
        print(f"    Women ({(~is_men).sum()} games): log-loss={ll_w:.4f}, brier={bs_w:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="goto_conversion submission generator and blender")
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--external-dir", default="data/external")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--generate", action="store_true", help="Generate goto submission from probability tables")
    parser.add_argument("--blend", action="store_true", help="Blend our submission with goto submission")
    parser.add_argument("--our", default=None, help="Path to our submission CSV")
    parser.add_argument("--goto", default=None, help="Path to goto submission CSV (auto-detected if --generate)")
    parser.add_argument("--weight-goto", type=float, default=0.70, help="Weight for goto predictions in blend")
    parser.add_argument("--method", default="prob_mean", choices=["logit_mean", "prob_mean"])
    parser.add_argument("--backtest-2025", action="store_true")
    parser.add_argument("--sample-submission", default=None, help="Path to sample submission CSV")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    external_dir = Path(args.external_dir)
    output_dir = Path(args.output_dir)

    if args.backtest_2025:
        print("=== Backtest 2025 ===")
        backtest_2025(data_dir, external_dir)
        return

    goto_path = Path(args.goto) if args.goto else output_dir / f"submission_goto_{args.year}.csv"

    if args.generate:
        print(f"=== Generating goto submission for {args.year} ===")
        sample_path = Path(args.sample_submission) if args.sample_submission else data_dir / "SampleSubmissionStage2.csv"
        generate_submission(args.year, data_dir, external_dir, sample_path, goto_path)

    if args.blend:
        our_path = Path(args.our) if args.our else output_dir / "submission_stage2_hybrid_m_advanced_sym_aug_glm__w_baseline_sym_aug_glm.csv"
        blend_output = output_dir / f"submission_FINAL_goto_blend_{args.year}.csv"
        print(f"\n=== Blending submissions ===")
        print(f"  Our: {our_path}")
        print(f"  Goto: {goto_path}")
        blend_submissions(our_path, goto_path, blend_output, args.weight_goto, args.method)

    if not args.generate and not args.blend:
        parser.print_help()


if __name__ == "__main__":
    main()
