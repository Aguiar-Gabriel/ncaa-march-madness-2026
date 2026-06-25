"""Meta-ensemble: combine multiple submission files in logit space."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CLIP_LOW = 0.025
CLIP_HIGH = 0.975


def safe_logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(p, 1e-3, 1.0 - 1e-3)
    return np.log(clipped / (1.0 - clipped))


def safe_sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def clip_probs(p: np.ndarray) -> np.ndarray:
    return np.clip(p, CLIP_LOW, CLIP_HIGH)


def ensemble_submissions(
    paths: list[Path],
    weights: list[float] | None = None,
    method: str = "logit_mean",
) -> pd.DataFrame:
    dfs = [pd.read_csv(p) for p in paths]
    base = dfs[0][["ID", "Pred"]].rename(columns={"Pred": "Pred_0"}).copy()
    for idx, df in enumerate(dfs[1:], start=1):
        renamed = df[["ID", "Pred"]].rename(columns={"Pred": f"Pred_{idx}"})
        base = base.merge(renamed, on="ID", how="inner", validate="one_to_one")
    pred_cols = [f"Pred_{idx}" for idx in range(len(dfs))]
    preds = base[pred_cols].to_numpy()

    if weights is None:
        w = np.ones(len(paths)) / len(paths)
    else:
        w = np.array(weights)
        if len(w) != len(paths):
            raise ValueError(f"Expected {len(paths)} weights, got {len(w)}.")
        w = w / w.sum()

    if method == "logit_mean":
        logits = safe_logit(preds)
        blended = safe_sigmoid(logits @ w)
    elif method == "prob_mean":
        blended = preds @ w
    elif method == "rank_mean":
        from scipy.stats import rankdata
        ranks = np.column_stack([rankdata(preds[:, i]) / len(preds) for i in range(preds.shape[1])])
        blended = ranks @ w
    else:
        raise ValueError(f"Unknown method: {method}")

    return base[["ID"]].assign(Pred=clip_probs(blended))


def main():
    parser = argparse.ArgumentParser(description="Meta-ensemble of submissions")
    parser.add_argument("submissions", nargs="+", help="Submission CSV files to ensemble")
    parser.add_argument("--output", "-o", default="artifacts/submission_meta_ensemble.csv")
    parser.add_argument("--method", default="logit_mean", choices=["logit_mean", "prob_mean", "rank_mean"])
    parser.add_argument("--weights", nargs="*", type=float, help="Weights for each submission")
    args = parser.parse_args()

    paths = [Path(p) for p in args.submissions]
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Submission file not found: {p}")

    result = ensemble_submissions(paths, weights=args.weights, method=args.method)
    result.to_csv(args.output, index=False)

    print(f"Ensembled {len(paths)} submissions ({args.method})")
    print(f"Output: {args.output}")
    print(f"Pred stats: mean={result['Pred'].mean():.4f}, std={result['Pred'].std():.4f}")
    print(f"Pred range: [{result['Pred'].min():.4f}, {result['Pred'].max():.4f}]")
    print(f"Rows: {len(result)}")


if __name__ == "__main__":
    main()
