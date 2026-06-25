"""Build womensProbabilitiesTable2026.csv from DraftKings betting odds.

Uses the same approach as the men's script: real DraftKings round-by-round market
odds processed with the Shin method (goto_conversion) for each round.

Previously used FanDuel championship odds + model-implied round values.
Now uses full DraftKings round-by-round data (captured 2026-03-19).

Source: DraftKings Sportsbook, 2026-03-19.

Usage:
    python build_goto_from_odds_women.py --output data/external/womensProbabilitiesTable2026.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import goto_conversion as gc
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 2026 Women's Tournament Odds (DraftKings, 2026-03-19)
# Columns: (seed, name, to_win, finals, f4, e8, s16, next_game)
# American odds: +300, -150 | Fractional: 10-1, 3-1
# next_game: None = TBD (faces First Four winner), "OFF" = no line (game played/pending)
# s16: "OFF" = market not yet posted (UConn only — already won R64)
#
# First Four matchups:
#   Nebraska (11) vs Richmond (11)    → winner faces Baylor (6)
#   Missouri St (16) vs Stephen F Austin (16) → winner faces Texas (1)
#   Virginia (10) vs Arizona St (10)  → winner faces Georgia (7)
#   Samford (16) vs Southern (16)     → winner faces South Carolina (1)
# ---------------------------------------------------------------------------
WOMENS_ODDS_2026 = [
    # seed, name,                  to_win,     finals,     f4,        e8,        s16,       next_game
    (1,  "UConn",              "-265",     "-600",     "-5000",   "-10000",  "-50000",  "OFF"),   # s16 OFF→-50000
    (1,  "UCLA",               "+550",     "+110",     "-280",    "-750",    "-3500",   "OFF"),
    (1,  "Texas",              "+700",     "+100",     "-350",    "-700",    "-2500",   None),    # TBD: vs MO St/SFA winner
    (1,  "South Carolina",     "+800",     "+450",     "-360",    "-750",    "-2000",   None),    # TBD: vs Samford/Southern winner
    (2,  "LSU",                "16-1",     "+300",     "+230",    "-360",    "-2500",   "OFF"),
    (2,  "Vanderbilt",         "50-1",     "30-1",     "13-1",    "-120",    "-650",    "OFF"),
    (2,  "Michigan",           "80-1",     "18-1",     "+400",    "-155",    "-550",    "OFF"),
    (3,  "Duke",               "100-1",    "40-1",     "12-1",    "+260",    "-500",    "OFF"),
    (2,  "Iowa",               "100-1",    "50-1",     "+650",    "+105",    "-475",    "-100000"),
    (3,  "Louisville",         "100-1",    "80-1",     "10-1",    "+175",    "-320",    "-100000"),
    (3,  "TCU",                "120-1",    "60-1",     "+700",    "+115",    "-360",    "OFF"),
    (4,  "Oklahoma",           "120-1",    "65-1",     "15-1",    "+650",    "-280",    "OFF"),
    (4,  "North Carolina",     "150-1",    "75-1",     "25-1",    "+950",    "-125",    "-50000"),
    (5,  "Maryland",           "150-1",    "75-1",     "40-1",    "15-1",    "+115",    "-50000"),
    (4,  "West Virginia",      "150-1",    "100-1",    "18-1",    "+700",    "-160",    "-50000"),
    (5,  "Kentucky",           "150-1",    "150-1",    "30-1",    "11-1",    "+160",    "-2400"),
    (3,  "Ohio St",            "200-1",    "100-1",    "20-1",    "+165",    "-285",    "OFF"),
    (5,  "Michigan St",        "200-1",    "100-1",    "45-1",    "19-1",    "+230",    "-3600"),
    (6,  "Notre Dame",         "200-1",    "100-1",    "60-1",    "+700",    "+270",    "-455"),
    (5,  "Ole Miss",           "200-1",    "100-1",    "70-1",    "16-1",    "+210",    "-1050"),
    (7,  "Texas Tech",         "200-1",    "100-1",    "350-1",   "65-1",    "19-1",    "-135"),
    (6,  "Baylor",             "200-1",    "120-1",    "350-1",   "60-1",    "+800",    None),    # TBD: vs Nebraska/Richmond winner
    (9,  "USC",                "200-1",    "150-1",    "75-1",    "22-1",    "11-1",    "-250"),
    (4,  "Minnesota",          "250-1",    "80-1",     "25-1",    "+600",    "-220",    "-10000"),
    (6,  "Washington",         "250-1",    "130-1",    "45-1",    "11-1",    "+425",    "-265"),
    (6,  "Alabama",            "250-1",    "150-1",    "75-1",    "13-1",    "+360",    "-440"),
    (10, "Tennessee",          "250-1",    "150-1",    "110-1",   "22-1",    "+850",    "+105"),
    (7,  "NC State",           "300-1",    "150-1",    "150-1",   "20-1",    "+800",    "-125"),
    (7,  "Illinois",           "400-1",    "300-1",    "250-1",   "28-1",    "+850",    "-175"),
    (8,  "Oregon",             "500-1",    "250-1",    "200-1",   "40-1",    "16-1",    "-170"),
    (8,  "Iowa St",            "500-1",    "250-1",    "200-1",   "90-1",    "50-1",    "-340"),
    (8,  "Oklahoma St",        "500-1",    "250-1",    "250-1",   "40-1",    "16-1",    "-238"),
    (9,  "Virginia Tech",      "500-1",    "250-1",    "250-1",   "120-1",   "28-1",    "+142"),
    (7,  "Georgia",            "500-1",    "350-1",    "140-1",   "22-1",    "+600",    None),    # TBD: vs Virginia/Arizona St winner
    (12, "James Madison",      "700-1",    "400-1",    "400-1",   "180-1",   "18-1",    "+1200"),
    (8,  "Clemson",            "700-1",    "500-1",    "300-1",   "120-1",   "35-1",    "+205"),
    (11, "South Dakota St",    "1000-1",   "500-1",    "300-1",   "50-1",    "11-1",    "+215"),
    (10, "Villanova",          "1000-1",   "500-1",    "350-1",   "60-1",    "18-1",    "+114"),
    (11, "Rhode Island",       "1000-1",   "500-1",    "400-1",   "90-1",    "18-1",    "+340"),
    (13, "Miami OH",           "1000-1",   "500-1",    "500-1",   "250-1",   "65-1",    "+4000"),
    (10, "Arizona St",         "1000-1",   "700-1",    "350-1",   "160-1",   "35-1",    "+124"),  # First Four vs Virginia
    (10, "Colorado",           "1000-1",   "800-1",    "300-1",   "40-1",    "11-1",    "+145"),
    (9,  "Syracuse",           "1000-1",   "800-1",    "500-1",   "140-1",   "75-1",    "+270"),
    (10, "Virginia",           "1000-1",   "1000-1",   "350-1",   "60-1",    "16-1",    "-148"),  # First Four vs Arizona St
    (11, "Nebraska",           "2000-1",   "1000-1",   "350-1",   "120-1",   "13-1",    "-198"),  # First Four vs Richmond
    (11, "Richmond",           "2000-1",   "1000-1",   "500-1",   "130-1",   "20-1",    "+164"),  # First Four vs Nebraska
    (9,  "Princeton",          "2000-1",   "1000-1",   "500-1",   "150-1",   "35-1",    "+195"),
    (14, "Vermont",            "2000-1",   "1000-1",   "500-1",   "250-1",   "30-1",    "+5000"),
    (12, "Colorado St",        "2000-1",   "1500-1",   "500-1",   "250-1",   "50-1",    "+1500"),
    (12, "Gonzaga",            "3000-1",   "1500-1",   "500-1",   "200-1",   "28-1",    "+675"),
    (16, "Stephen F Austin",   "3000-1",   "1500-1",   "500-1",   "250-1",   "200-1",   "+124"),  # First Four vs Missouri St
    (15, "High Point",         "3000-1",   "2000-1",   "800-1",   "250-1",   "200-1",   "OFF"),
    (14, "Charleston",         "5000-1",   "2500-1",   "500-1",   "250-1",   "120-1",   "OFF"),
    (14, "UC San Diego",       "5000-1",   "2500-1",   "500-1",   "250-1",   "120-1",   "OFF"),
    (13, "Idaho",              "5000-1",   "2500-1",   "500-1",   "250-1",   "160-1",   "OFF"),
    (16, "Southern",           "5000-1",   "2500-1",   "500-1",   "250-1",   "200-1",   "-162"),  # First Four vs Samford
    (16, "Missouri St",        "5000-1",   "2500-1",   "500-1",   "250-1",   "200-1",   "-148"),  # First Four vs Stephen F Austin
    (16, "Samford",            "5000-1",   "2500-1",   "500-1",   "250-1",   "200-1",   "+136"),  # First Four vs Southern
    (15, "Holy Cross",         "5000-1",   "2500-1",   "500-1",   "250-1",   "200-1",   "OFF"),
    (15, "Jacksonville",       "5000-1",   "2500-1",   "500-1",   "250-1",   "200-1",   "OFF"),
    (16, "Cal Baptist",        "5000-1",   "2500-1",   "500-1",   "250-1",   "200-1",   "OFF"),
    (13, "Green Bay",          "5000-1",   "2500-1",   "500-1",   "250-1",   "60-1",    "+3000"),
    (15, "Fairleigh Dickinson","5000-1",   "2500-1",   "500-1",   "250-1",   "75-1",    "+5000"),
    (11, "Fairfield",          "5000-1",   "2500-1",   "800-1",   "120-1",   "20-1",    "+350"),
    (13, "Western Illinois",   "5000-1",   "2500-1",   "800-1",   "250-1",   "100-1",   "+4000"),
    (12, "Murray St",          "5000-1",   "2500-1",   "800-1",   "250-1",   "200-1",   "+4000"),
    (14, "Howard",             "5000-1",   "2500-1",   "800-1",   "250-1",   "200-1",   "OFF"),
    (16, "UTSA",               "5000-1",   "2500-1",   "800-1",   "250-1",   "200-1",   "OFF"),
]

# First Four matchups: (team_a, team_b)
FIRST_FOUR_PAIRS = [
    ("Nebraska",        "Richmond"),        # 11-seed play-in
    ("Missouri St",     "Stephen F Austin"),# 16-seed play-in
    ("Virginia",        "Arizona St"),      # 10-seed play-in
    ("Samford",         "Southern"),        # 16-seed play-in
]

# TBD teams: face First Four winner, no next_game odds available.
# Historical seed win-rate estimates for women's R64.
TBD_RD1_ESTIMATES = {
    "Texas":        0.975,  # 1-seed vs 16-seed First Four winner
    "South Carolina": 0.975,  # 1-seed vs 16-seed First Four winner
    "Baylor":       0.620,  # 6-seed vs 11-seed First Four winner
    "Georgia":      0.580,  # 7-seed vs 10-seed First Four winner
}

# OFF teams: no next_game line (game already played or pending schedule).
# Use historical seed-based R64 win-rate estimates.
OFF_RD1_ESTIMATES = {
    "UConn":        0.95,   # 1-seed
    "UCLA":         0.95,   # 1-seed
    "LSU":          0.85,   # 2-seed
    "Vanderbilt":   0.85,   # 2-seed
    "Michigan":     0.85,   # 2-seed
    "Duke":         0.79,   # 3-seed
    "TCU":          0.79,   # 3-seed
    "Oklahoma":     0.76,   # 4-seed
    "Ohio St":      0.79,   # 3-seed
    "High Point":   0.16,   # 15-seed
    "Charleston":   0.20,   # 14-seed
    "UC San Diego": 0.20,   # 14-seed
    "Idaho":        0.21,   # 13-seed
    "Holy Cross":   0.16,   # 15-seed
    "Jacksonville": 0.16,   # 15-seed
    "Cal Baptist":  0.03,   # 16-seed
    "Howard":       0.20,   # 14-seed
    "UTSA":         0.03,   # 16-seed
}


def parse_odds_to_decimal(odds_str: str) -> float:
    """Convert American (+300, -150) or fractional (10-1, 3-1) odds to decimal."""
    s = str(odds_str).strip()

    if s.startswith("+") or s.startswith("-"):
        american = int(s)
        if american > 0:
            return 1.0 + american / 100.0
        else:
            return 1.0 + 100.0 / abs(american)

    if "-" in s:
        num, den = s.split("-", 1)
        return 1.0 + int(num) / int(den)

    raise ValueError(f"Cannot parse odds: {odds_str!r}")


def shin_fair_probs(
    decimal_odds: list[float],
    total: float,
    multiplicative_fallback: bool = True,
) -> list[float]:
    """Apply goto_conversion (Shin method) to remove bookmaker overround."""
    return list(
        gc.goto_conversion(
            decimal_odds,
            total=total,
            multiplicativeIfImprudentOdds=multiplicative_fallback,
        )
    )


def build_table(output_path: Path) -> pd.DataFrame:
    names = [row[1] for row in WOMENS_ODDS_2026]
    seeds = [row[0] for row in WOMENS_ODDS_2026]
    n = len(WOMENS_ODDS_2026)

    first_four_names = {name for pair in FIRST_FOUR_PAIRS for name in pair}
    tbd_names = set(TBD_RD1_ESTIMATES.keys())
    off_names = set(OFF_RD1_ESTIMATES.keys())

    # --- rd2–rd6: apply Shin method on all 68 teams together ---
    # UConn's s16 is "OFF" → already substituted with "-50000" in the data table.
    col_idx_to_total = {
        2: 1.0,   # to_win   → rd6 (champion)
        3: 2.0,   # finals   → rd5
        4: 4.0,   # f4       → rd4
        5: 8.0,   # e8       → rd3
        6: 16.0,  # s16      → rd2
    }
    rd_columns: dict[str, list[float]] = {}
    for col_idx, total in col_idx_to_total.items():
        odds_str_list = [row[col_idx] for row in WOMENS_ODDS_2026]
        decimal_list = [parse_odds_to_decimal(o) for o in odds_str_list]
        probs = shin_fair_probs(decimal_list, total=total)
        rd_name = {2: "rd6_win", 3: "rd5_win", 4: "rd4_win", 5: "rd3_win", 6: "rd2_win"}[col_idx]
        rd_columns[rd_name] = probs

    # --- rd1: four categories ---
    rd1 = [0.0] * n
    name_to_idx = {row[1]: i for i, row in enumerate(WOMENS_ODDS_2026)}

    # 1) TBD teams (face First Four winner): use historical estimates
    for name, p in TBD_RD1_ESTIMATES.items():
        rd1[name_to_idx[name]] = p

    # 2) OFF teams (no next_game line): use seed-based historical estimates
    for name, p in OFF_RD1_ESTIMATES.items():
        rd1[name_to_idx[name]] = p

    # 3) First Four pairs: per-pair Shin (total=1.0 per game)
    for name_a, name_b in FIRST_FOUR_PAIRS:
        row_a = WOMENS_ODDS_2026[name_to_idx[name_a]]
        row_b = WOMENS_ODDS_2026[name_to_idx[name_b]]
        odds_a = parse_odds_to_decimal(row_a[7])
        odds_b = parse_odds_to_decimal(row_b[7])
        p_a, p_b = shin_fair_probs([odds_a, odds_b], total=1.0)
        rd1[name_to_idx[name_a]] = p_a
        rd1[name_to_idx[name_b]] = p_b

    # 4) Regular teams (has actual next_game odds, not in any special category): Shin on group
    #    38 regular teams = 19 games → total=19.0
    regular_indices = [
        i for i, row in enumerate(WOMENS_ODDS_2026)
        if row[1] not in first_four_names
        and row[1] not in tbd_names
        and row[1] not in off_names
    ]
    regular_odds = [parse_odds_to_decimal(WOMENS_ODDS_2026[i][7]) for i in regular_indices]
    regular_probs = shin_fair_probs(regular_odds, total=19.0)
    for i, idx in enumerate(regular_indices):
        rd1[idx] = regular_probs[i]

    # --- Elo_Rating: proxy from championship probability (scaled) ---
    rd6_arr = np.array(rd_columns["rd6_win"])
    with np.errstate(divide="ignore"):
        logit_rd6 = np.log(np.clip(rd6_arr, 1e-9, 1 - 1e-9) / np.clip(1 - rd6_arr, 1e-9, 1))
    elo_ratings = 1500 + logit_rd6 * 100

    df = pd.DataFrame(
        {
            "player": names,
            "Elo_Rating": elo_ratings,
            "rd1_win": rd1,
            "rd2_win": rd_columns["rd2_win"],
            "rd3_win": rd_columns["rd3_win"],
            "rd4_win": rd_columns["rd4_win"],
            "rd5_win": rd_columns["rd5_win"],
            "rd6_win": rd_columns["rd6_win"],
        }
    )

    # Sanity checks
    for col, expected_sum in [
        ("rd6_win", 1.0), ("rd5_win", 2.0), ("rd4_win", 4.0),
        ("rd3_win", 8.0), ("rd2_win", 16.0),
    ]:
        actual = df[col].sum()
        print(f"  {col}: sum={actual:.4f}  (expected {expected_sum:.1f})")

    print(f"  rd1_win: sum={df['rd1_win'].sum():.4f}  (approx 32–35 expected for 68 teams)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nSaved {len(df)} teams to {output_path}")
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build women's goto probability table from DraftKings odds.")
    parser.add_argument(
        "--output",
        default="data/external/womensProbabilitiesTable2026.csv",
        help="Path for output CSV.",
    )
    parser.add_argument("--preview", action="store_true", help="Print top-10 teams and exit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)

    print("Building 2026 women's goto probability table from DraftKings odds...")
    df = build_table(output_path)

    if args.preview:
        print("\nTop 20 teams by championship probability:")
        preview = df.nlargest(20, "rd6_win")[["player", "rd1_win", "rd2_win", "rd3_win",
                                               "rd4_win", "rd5_win", "rd6_win"]]
        print(preview.to_string(index=False, float_format="{:.4f}".format))
    else:
        print("\nTop 10 teams by championship probability:")
        preview = df.nlargest(10, "rd6_win")[["player", "rd6_win", "rd5_win", "rd4_win"]]
        print(preview.to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
