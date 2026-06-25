from __future__ import annotations

import argparse
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from ensemble_submissions import ensemble_submissions
from generate_goto_blend import generate_submission


GOTO_BASE_URL = "https://raw.githubusercontent.com/gotoConversion/goto_conversion/main/goto_conversion/outputFiles"


def download_probability_tables(year: int, external_dir: Path, force: bool = False) -> list[Path]:
    external_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for name in [f"mensProbabilitiesTable{year}.csv", f"womensProbabilitiesTable{year}.csv"]:
        destination = external_dir / name
        if destination.exists() and not force:
            downloaded.append(destination)
            continue
        try:
            with urllib.request.urlopen(f"{GOTO_BASE_URL}/{name}") as response:
                destination.write_bytes(response.read())
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise FileNotFoundError(
                    f"Public goto table not published yet for {year}: {name} ({GOTO_BASE_URL})"
                ) from exc
            raise
        downloaded.append(destination)
    return downloaded


def save_candidate(
    output_path: Path,
    input_paths: list[Path],
    weights: list[float] | None,
    method: str,
) -> Path:
    result = ensemble_submissions(input_paths, weights=weights, method=method)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return output_path


def summarize_submission(name: str, path: Path) -> dict[str, object]:
    df = pd.read_csv(path)
    preds = df["Pred"].to_numpy()
    return {
        "candidate": name,
        "path": str(path),
        "rows": len(df),
        "mean": float(preds.mean()),
        "std": float(preds.std()),
        "min": float(preds.min()),
        "max": float(preds.max()),
        "lt_0_05": int((preds < 0.05).sum()),
        "gt_0_95": int((preds > 0.95).sum()),
    }


def load_aligned_predictions(named_paths: dict[str, Path]) -> pd.DataFrame:
    items = list(named_paths.items())
    base_name, base_path = items[0]
    aligned = pd.read_csv(base_path)[["ID", "Pred"]].rename(columns={"Pred": base_name})
    for name, path in items[1:]:
        current = pd.read_csv(path)[["ID", "Pred"]].rename(columns={"Pred": name})
        aligned = aligned.merge(current, on="ID", how="inner", validate="one_to_one")
    return aligned.sort_values("ID").reset_index(drop=True)


def build_pairwise_diagnostics(aligned: pd.DataFrame, candidate_names: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for i, left in enumerate(candidate_names):
        for right in candidate_names[i + 1:]:
            left_vals = aligned[left].to_numpy()
            right_vals = aligned[right].to_numpy()
            rows.append(
                {
                    "left": left,
                    "right": right,
                    "corr": float(np.corrcoef(left_vals, right_vals)[0, 1]),
                    "mean_abs_diff": float(np.mean(np.abs(left_vals - right_vals))),
                    "max_abs_diff": float(np.max(np.abs(left_vals - right_vals))),
                }
            )
    return pd.DataFrame(rows).sort_values(["mean_abs_diff", "max_abs_diff"], ascending=False).reset_index(drop=True)


def build_top_disagreements(aligned: pd.DataFrame, candidate_names: list[str], top_n: int = 200) -> pd.DataFrame:
    score_frame = aligned[["ID"] + candidate_names].copy()
    values = score_frame[candidate_names].to_numpy()
    score_frame["pred_std"] = values.std(axis=1)
    score_frame["pred_range"] = values.max(axis=1) - values.min(axis=1)
    return score_frame.sort_values(["pred_std", "pred_range"], ascending=False).head(top_n).reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare candidate submissions for Selection Sunday 2026.")
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--external-dir", default="data/external")
    parser.add_argument("--output-dir", default="artifacts/selection_sunday_2026")
    parser.add_argument("--sample-submission", default="data/SampleSubmissionStage2.csv")
    parser.add_argument(
        "--hybrid-path",
        default="artifacts/submission_stage2_hybrid_m_advanced_sym_aug_glm__w_baseline_sym_aug_glm.csv",
    )
    parser.add_argument("--metastack-path", default="artifacts/submission_stage2_metastack_reference.csv")
    parser.add_argument("--download-goto", action="store_true", help="Download the public goto tables for the given year.")
    parser.add_argument("--force-download", action="store_true", help="Overwrite existing goto tables if they already exist.")
    parser.add_argument("--skip-goto-generate", action="store_true", help="Reuse an existing generated goto submission.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    year = args.year
    data_dir = Path(args.data_dir)
    external_dir = Path(args.external_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.download_goto:
        files = download_probability_tables(year, external_dir, force=args.force_download)
        for path in files:
            print(f"downloaded: {path}")

    hybrid_path = Path(args.hybrid_path)
    metastack_path = Path(args.metastack_path)
    for path in [hybrid_path, metastack_path]:
        if not path.exists():
            raise FileNotFoundError(f"Required submission missing: {path}")

    goto_submission_path = output_dir / f"submission_goto_{year}.csv"
    if not args.skip_goto_generate:
        generate_submission(
            year,
            data_dir,
            external_dir,
            Path(args.sample_submission),
            goto_submission_path,
        )
    elif not goto_submission_path.exists():
        raise FileNotFoundError(f"Missing goto submission: {goto_submission_path}")

    candidates = {
        "pure_hybrid": save_candidate(output_dir / f"candidate_pure_hybrid_{year}.csv", [hybrid_path], None, "prob_mean"),
        "pure_metastack": save_candidate(output_dir / f"candidate_pure_metastack_{year}.csv", [metastack_path], None, "prob_mean"),
        "pure_goto": save_candidate(output_dir / f"candidate_pure_goto_{year}.csv", [goto_submission_path], None, "prob_mean"),
        "robust_2yr_logit": save_candidate(
            output_dir / f"candidate_robust_2yr_logit_{year}.csv",
            [goto_submission_path, hybrid_path, metastack_path],
            [0.38, 0.45, 0.17],
            "logit_mean",
        ),
        "simple_2yr_goto_hybrid_logit": save_candidate(
            output_dir / f"candidate_simple_2yr_goto_hybrid_logit_{year}.csv",
            [goto_submission_path, hybrid_path],
            [0.37, 0.63],
            "logit_mean",
        ),
        "aggressive_2025_goto_metastack_prob": save_candidate(
            output_dir / f"candidate_aggressive_2025_goto_metastack_prob_{year}.csv",
            [goto_submission_path, metastack_path],
            [0.43, 0.57],
            "prob_mean",
        ),
    }

    summary = pd.DataFrame(
        [summarize_submission(name, path) for name, path in candidates.items()]
    ).sort_values(["std", "candidate"], ascending=[False, True]).reset_index(drop=True)
    aligned = load_aligned_predictions(candidates)
    pairwise = build_pairwise_diagnostics(aligned, list(candidates))
    disagreements = build_top_disagreements(aligned, list(candidates))

    summary.to_csv(output_dir / f"candidate_summary_{year}.csv", index=False)
    pairwise.to_csv(output_dir / f"candidate_pairwise_{year}.csv", index=False)
    disagreements.to_csv(output_dir / f"candidate_top_disagreements_{year}.csv", index=False)

    print(f"Selection Sunday candidate pack ready for {year}")
    print(summary.to_string(index=False))
    print(f"Saved summary to {output_dir / f'candidate_summary_{year}.csv'}")
    print(f"Saved pairwise diagnostics to {output_dir / f'candidate_pairwise_{year}.csv'}")
    print(f"Saved disagreements to {output_dir / f'candidate_top_disagreements_{year}.csv'}")


if __name__ == "__main__":
    main()
