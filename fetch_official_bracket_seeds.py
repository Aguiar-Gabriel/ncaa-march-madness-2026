from __future__ import annotations

import argparse
import urllib.request
from io import StringIO
from pathlib import Path

import pandas as pd

from generate_goto_blend import load_spelling_map, map_team_name


USER_AGENT = "Mozilla/5.0"
REGION_CODES = ["W", "X", "Y", "Z"]
BRACKET_URLS = {
    "M": "https://en.wikipedia.org/wiki/2026_NCAA_Division_I_men%27s_basketball_tournament",
    "W": "https://en.wikipedia.org/wiki/2026_NCAA_Division_I_women%27s_basketball_tournament",
}
OVERRIDE_FILES = {
    "M": "MNCAATourneySeeds_override.csv",
    "W": "WNCAATourneySeeds_override.csv",
}


def fetch_html(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request) as response:
        return response.read().decode("utf-8")


def extract_region_tables(html: str) -> list[pd.DataFrame]:
    region_tables: list[pd.DataFrame] = []
    seen_signatures: set[tuple[str, ...]] = set()
    tables = pd.read_html(StringIO(html))
    for table in tables:
        if "Seed" not in table.columns or "School" not in table.columns:
            continue
        current = table[["Seed", "School"]].copy()
        current["Seed"] = current["Seed"].astype(str).str.strip()
        current["School"] = current["School"].astype(str).str.strip()
        current = current[current["Seed"].str.contains(r"\d", regex=True)].reset_index(drop=True)
        if len(current) < 16:
            continue
        signature = tuple(current["School"].tolist())
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        region_tables.append(current)
    if len(region_tables) != 4:
        raise ValueError(f"Expected 4 unique region tables, found {len(region_tables)}.")
    return region_tables


def build_seed_rows(
    year: int,
    gender: str,
    region_tables: list[pd.DataFrame],
    data_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    spelling_map = load_spelling_map(data_dir, gender)
    rows: list[dict[str, object]] = []
    mapping_rows: list[dict[str, object]] = []
    unmatched: list[str] = []

    for region_code, region_table in zip(REGION_CODES, region_tables):
        current = region_table.copy()
        current["SeedNum"] = current["Seed"].str.extract(r"(\d+)").astype(int)
        duplicate_counts = current["SeedNum"].value_counts().to_dict()
        seen_seed_counts: dict[int, int] = {}

        for row in current.itertuples(index=False):
            seed_num = int(row.SeedNum)
            seen_seed_counts[seed_num] = seen_seed_counts.get(seed_num, 0) + 1
            seed_value = f"{region_code}{seed_num:02d}"
            if duplicate_counts[seed_num] > 1:
                suffix = chr(ord("a") + seen_seed_counts[seed_num] - 1)
                seed_value = f"{seed_value}{suffix}"

            school = str(row.School).strip()
            team_id = map_team_name(school, spelling_map)
            if team_id is None:
                unmatched.append(f"{gender}:{school}")
                continue

            rows.append({"Season": year, "Seed": seed_value, "TeamID": team_id})
            mapping_rows.append(
                {
                    "Season": year,
                    "Gender": gender,
                    "Region": region_code,
                    "Seed": seed_value,
                    "School": school,
                    "TeamID": team_id,
                }
            )

    if unmatched:
        raise ValueError(f"Could not map bracket teams to TeamID: {sorted(set(unmatched))}")

    seed_df = pd.DataFrame(rows).sort_values(["Seed", "TeamID"]).reset_index(drop=True)
    mapping_df = pd.DataFrame(mapping_rows).sort_values(["Region", "Seed", "School"]).reset_index(drop=True)
    return seed_df, mapping_df


def merge_override(path: Path, rows: pd.DataFrame, year: int) -> pd.DataFrame:
    if path.exists():
        existing = pd.read_csv(path)
        existing = existing[existing["Season"] != year]
        rows = pd.concat([existing, rows], ignore_index=True)
    return rows.sort_values(["Season", "Seed", "TeamID"]).reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch official 2026 bracket seeds from public bracket pages.")
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="data/external")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mapping_frames: list[pd.DataFrame] = []
    for gender in ["M", "W"]:
        html = fetch_html(BRACKET_URLS[gender])
        region_tables = extract_region_tables(html)
        seed_df, mapping_df = build_seed_rows(args.year, gender, region_tables, data_dir)

        override_path = output_dir / OVERRIDE_FILES[gender]
        merged = merge_override(override_path, seed_df, args.year)
        merged.to_csv(override_path, index=False)
        mapping_frames.append(mapping_df)

        print(f"{gender}: wrote {len(seed_df)} rows to {override_path}")

    mapping_path = output_dir / f"official_bracket_seed_mapping_{args.year}.csv"
    pd.concat(mapping_frames, ignore_index=True).to_csv(mapping_path, index=False)
    print(f"Saved mapping to {mapping_path}")


if __name__ == "__main__":
    main()
