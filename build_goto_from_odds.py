"""Build mensProbabilitiesTable2026.csv from DraftKings betting odds via ESPN.

The goto_conversion package removes bookmaker overround using the Shin method, converting
raw odds to fair win probabilities for each tournament round.

Source: DraftKings Sportsbook via ESPN, captured ~2026-03-15.

Usage:
    python build_goto_from_odds.py --output data/external/mensProbabilitiesTable2026.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import goto_conversion as gc
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 2026 Men's Tournament Odds (DraftKings via ESPN)
# Columns: (seed, name, to_win, reach_finals, final_four, elite_eight, sweet_16, next_game)
# American odds: +300, -150 | Fractional: 10-1, 3-1 | None = TBD (no odds yet)
#
# Bracket First Four (from official seeds):
#   X11a (Texas) vs X11b (NC State)  → winner faces X06 (BYU)      [TBD]
#   Y16a (Prairie View) vs Y16b (Lehigh) → winner faces Y01 (Florida) [TBD]
#   Z11a (Miami OH) vs Z11b (SMU)     → winner faces Z06 (Tennessee) [TBD]
#   Z16a (UMBC) vs Z16b (Howard)      → winner faces Z01 (Michigan)  [TBD]
# ---------------------------------------------------------------------------
MENS_ODDS_2026 = [
    # seed, name,                  to_win,    finals,    f4,       e8,       s16,      next_game
    # Updated 2026-03-18 from DraftKings via ESPN. NC State & UMBC eliminated in First Four.
    (1,  "Duke",               "+360",    "+140",    "-135",   "-255",   "-600",   "-20000"),
    (1,  "Michigan",           "+370",    "+155",    "-130",   "-380",   "-900",   "-50000"),
    (1,  "Arizona",            "+380",    "+175",    "-120",   "-275",   "-800",   "-100000"),
    (1,  "Florida",            "+750",    "+350",    "+165",   "-160",   "-450",   None),    # TBD: vs Prairie View/Lehigh winner
    (2,  "Houston",            "12-1",    "+475",    "+250",   "+110",   "-280",   "-8000"),
    (2,  "Iowa St",            "18-1",    "+750",    "+245",   "-130",   "-400",   "-8000"),
    (3,  "Illinois",           "22-1",    "+800",    "+310",   "+120",   "-400",   "-6500"),
    (2,  "Purdue",             "25-1",    "+900",    "+360",   "+105",   "-330",   "-8000"),
    (2,  "UConn",              "25-1",    "13-1",    "+600",   "+170",   "-200",   "-4500"),
    (3,  "Michigan St",        "55-1",    "17-1",    "+700",   "+200",   "-135",   "-1800"),
    (3,  "Gonzaga",            "60-1",    "18-1",    "+500",   "+160",   "-225",   "-3200"),
    (4,  "Arkansas",           "60-1",    "30-1",    "11-1",   "+450",   "-120",   "-1450"),
    (4,  "Kansas",             "60-1",    "30-1",    "15-1",   "+650",   "+125",   "-1200"),
    (5,  "St John's",          "75-1",    "20-1",    "+900",   "+475",   "-105",   "-600"),
    (3,  "Virginia",           "75-1",    "30-1",    "11-1",   "+310",   "-125",   "-2800"),
    (5,  "Vanderbilt",         "75-1",    "30-1",    "11-1",   "+350",   "-110",   "-700"),
    (5,  "Wisconsin",          "100-1",   "35-1",    "15-1",   "+550",   "+120",   "-500"),
    (4,  "Nebraska",           "120-1",   "40-1",    "11-1",   "+400",   "-105",   "-1000"),
    (5,  "Texas Tech",         "130-1",   "35-1",    "17-1",   "+600",   "+105",   "-340"),
    (6,  "Tennessee",          "130-1",   "40-1",    "13-1",   "+400",   "+130",   None),    # TBD: vs SMU/Miami OH winner
    (6,  "Louisville",         "150-1",   "30-1",    "13-1",   "+360",   "+150",   "-225"),
    (7,  "UCLA",               "180-1",   "55-1",    "22-1",   "+550",   "+200",   "-250"),
    (4,  "Alabama",            "180-1",   "60-1",    "22-1",   "+750",   "-120",   "-800"),
    (8,  "Ohio St",            "250-1",   "60-1",    "25-1",   "11-1",   "+700",   "-142"),
    (7,  "Kentucky",           "250-1",   "90-1",    "45-1",   "13-1",   "+550",   "-162"),
    (7,  "Saint Mary's",       "300-1",   "75-1",    "35-1",   "11-1",   "+360",   "-162"),
    (9,  "Iowa",               "300-1",   "140-1",   "45-1",   "16-1",   "+700",   "-135"),
    (6,  "North Carolina",     "300-1",   "180-1",   "60-1",   "20-1",   "+600",   "-142"),
    (6,  "BYU",                "350-1",   "130-1",   "60-1",   "10-1",   "+400",   "-148"),
    (11, "Texas",              "400-1",   "200-1",   "70-1",   "18-1",   "+650",   "+124"),  # Won First Four vs NC State
    (8,  "Clemson",            "500-1",   "110-1",   "65-1",   "19-1",   "+750",   "+114"),
    (7,  "Miami FL",           "500-1",   "120-1",   "50-1",   "11-1",   "+400",   "-130"),
    (8,  "Villanova",          "500-1",   "180-1",   "75-1",   "25-1",   "+950",   "+105"),
    (8,  "Georgia",            "500-1",   "200-1",   "65-1",   "20-1",   "+900",   "-148"),
    (10, "Santa Clara",        "500-1",   "200-1",   "75-1",   "19-1",   "+800",   "+136"),
    (9,  "Utah St",            "500-1",   "200-1",   "90-1",   "25-1",   "10-1",   "-125"),
    (10, "Missouri",           "500-1",   "250-1",   "130-1",  "30-1",   "+950",   "+110"),
    (11, "SMU",                "500-1",   "250-1",   "180-1",  "45-1",   "10-1",   "-310"),  # First Four vs Miami OH
    (11, "VCU",                "500-1",   "300-1",   "150-1",  "35-1",   "+750",   "+120"),
    (9,  "TCU",                "500-1",   "350-1",   "130-1",  "45-1",   "16-1",   "+120"),
    (10, "Texas A&M",          "500-1",   "400-1",   "140-1",  "30-1",   "+900",   "+136"),
    (9,  "Saint Louis",        "800-1",   "300-1",   "170-1",  "45-1",   "15-1",   "+124"),
    (10, "UCF",                "800-1",   "600-1",   "450-1",  "50-1",   "14-1",   "+205"),
    (11, "South Florida",      "1000-1",  "400-1",   "190-1",  "40-1",   "12-1",   "+185"),
    (12, "McNeese",            "1000-1",  "400-1",   "300-1",  "75-1",   "20-1",   "+500"),
    (12, "Akron",              "1000-1",  "700-1",   "500-1",  "140-1",  "20-1",   "+270"),
    (11, "Miami OH",           "1500-1",  "1000-1",  "700-1",  "200-1",  "100-1",  "+250"),  # First Four vs SMU
    (14, "Pennsylvania",       "1500-1",  "1000-1",  "700-1",  "400-1",  "110-1",  "+2000"),
    (12, "Northern Iowa",      "2000-1",  "350-1",   "250-1",  "65-1",   "12-1",   "+440"),
    (14, "North Dakota St",    "2000-1",  "400-1",   "500-1",  "250-1",  "50-1",   "+1000"),
    (13, "Hofstra",            "2000-1",  "600-1",   "400-1",  "100-1",  "25-1",   "+550"),
    (12, "High Point",         "2000-1",  "600-1",   "400-1",  "150-1",  "30-1",   "+380"),
    (13, "Troy",               "2000-1",  "800-1",   "500-1",  "300-1",  "55-1",   "+650"),
    (13, "Hawaii",             "2000-1",  "800-1",   "500-1",  "350-1",  "60-1",   "+850"),
    (13, "Cal Baptist",        "2000-1",  "1000-1",  "500-1",  "250-1",  "22-1",   "+750"),
    (16, "Howard",             "2000-1",  "1000-1",  "600-1",  "350-1",  "200-1",  "+4000"),  # Won First Four vs UMBC
    (16, "Long Island",        "2000-1",  "1000-1",  "600-1",  "350-1",  "400-1",  "+5000"),
    (15, "Idaho",              "2000-1",  "1000-1",  "600-1",  "400-1",  "90-1",   "+2200"),
    (14, "Kennesaw St",        "2000-1",  "1000-1",  "600-1",  "400-1",  "120-1",  "+1400"),
    (15, "Queens NC",          "2000-1",  "1000-1",  "600-1",  "400-1",  "200-1",  "+2200"),
    (16, "Lehigh",             "2000-1",  "1000-1",  "600-1",  "400-1",  "500-1",  "-166"),  # First Four vs Prairie View
    (15, "Furman",             "2000-1",  "1000-1",  "800-1",  "250-1",  "120-1",  "+1700"),
    (16, "Siena",              "2000-1",  "1000-1",  "800-1",  "300-1",  "200-1",  "+3500"),
    (14, "Wright St",          "2000-1",  "1000-1",  "800-1",  "350-1",  "100-1",  "+1300"),
    (15, "Tennessee St",       "2000-1",  "1000-1",  "800-1",  "400-1",  "300-1",  "+2200"),
    (16, "Prairie View",       "2000-1",  "1000-1",  "800-1",  "400-1",  "500-1",  "+140"),  # First Four vs Lehigh
]

# First Four matchups: (team_a, team_b) — remaining pairs (2 of 4 already played)
# Played: Texas beat NC State, Howard beat UMBC (both eliminated from odds board)
FIRST_FOUR_PAIRS = [
    ("Prairie View","Lehigh"),        # Y16a vs Y16b (upcoming)
    ("Miami OH",    "SMU"),           # Z11a vs Z11b (upcoming)
]

# TBD teams and estimated rd1 (probability of winning Round of 64)
# Based on historical seed matchup rates with play-in winners
TBD_RD1_ESTIMATES = {
    "Florida":    0.975,   # 1-seed vs 16-seed First Four winner (Prairie View/Lehigh)
    "Tennessee":  0.620,   # 6-seed vs 11-seed First Four winner (SMU/Miami OH)
}


def parse_odds_to_decimal(odds_str: str) -> float:
    """Convert American (+300, -150) or fractional (10-1, 3-1) odds to decimal."""
    s = str(odds_str).strip()

    # American odds: leading + or -
    if s.startswith("+") or s.startswith("-"):
        american = int(s)
        if american > 0:
            return 1.0 + american / 100.0
        else:
            return 1.0 + 100.0 / abs(american)

    # Fractional: "10-1", "2000-1"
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
    names = [row[1] for row in MENS_ODDS_2026]
    seeds = [row[0] for row in MENS_ODDS_2026]
    n = len(MENS_ODDS_2026)

    first_four_names = {name for pair in FIRST_FOUR_PAIRS for name in pair}
    tbd_names = set(TBD_RD1_ESTIMATES.keys())

    # --- rd2–rd6: apply Shin method on all 68 teams together ---
    col_idx_to_total = {
        2: 1.0,   # to_win   → rd6 (champion)
        3: 2.0,   # finals   → rd5
        4: 4.0,   # f4       → rd4
        5: 8.0,   # e8       → rd3
        6: 16.0,  # s16      → rd2
    }
    rd_columns: dict[str, list[float]] = {}
    for col_idx, total in col_idx_to_total.items():
        odds_str_list = [row[col_idx] for row in MENS_ODDS_2026]
        decimal_list = [parse_odds_to_decimal(o) for o in odds_str_list]
        probs = shin_fair_probs(decimal_list, total=total)
        rd_name = {2: "rd6_win", 3: "rd5_win", 4: "rd4_win", 5: "rd3_win", 6: "rd2_win"}[col_idx]
        rd_columns[rd_name] = probs

    # --- rd1: three categories ---
    rd1 = [0.0] * n
    name_to_idx = {row[1]: i for i, row in enumerate(MENS_ODDS_2026)}

    # 1) TBD teams: use historical estimates
    for name, p in TBD_RD1_ESTIMATES.items():
        rd1[name_to_idx[name]] = p

    # 2) First Four teams: per-pair Shin de-juicing (total=1.0 per game)
    for name_a, name_b in FIRST_FOUR_PAIRS:
        row_a = MENS_ODDS_2026[name_to_idx[name_a]]
        row_b = MENS_ODDS_2026[name_to_idx[name_b]]
        odds_a = parse_odds_to_decimal(row_a[7])
        odds_b = parse_odds_to_decimal(row_b[7])
        p_a, p_b = shin_fair_probs([odds_a, odds_b], total=1.0)
        rd1[name_to_idx[name_a]] = p_a
        rd1[name_to_idx[name_b]] = p_b

    # 3) Regular teams (no First Four, no TBD): Shin on all 60 together, total=30
    regular_indices = [
        i for i, row in enumerate(MENS_ODDS_2026)
        if row[1] not in first_four_names and row[1] not in tbd_names
    ]
    regular_odds = [parse_odds_to_decimal(MENS_ODDS_2026[i][7]) for i in regular_indices]
    regular_probs = shin_fair_probs(regular_odds, total=30.0)
    for i, idx in enumerate(regular_indices):
        rd1[idx] = regular_probs[i]

    # --- Elo_Rating: proxy from championship probability (scaled) ---
    rd6_arr = np.array(rd_columns["rd6_win"])
    # Logit-scale, offset to center around 1500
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

    # rd1 sum is not exactly 32 due to mixed processing — just report it
    print(f"  rd1_win: sum={df['rd1_win'].sum():.4f}  (approx 32–34 expected for 68 teams)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nSaved {len(df)} teams to {output_path}")
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build goto probability table from DraftKings odds.")
    parser.add_argument(
        "--output",
        default="data/external/mensProbabilitiesTable2026.csv",
        help="Path for output CSV.",
    )
    parser.add_argument("--preview", action="store_true", help="Print top-10 teams and exit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)

    print("Building 2026 men's goto probability table from DraftKings odds...")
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
