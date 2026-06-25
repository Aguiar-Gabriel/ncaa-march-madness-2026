from pathlib import Path
import sys

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ensemble_submissions import ensemble_submissions


def test_ensemble_submissions_aligns_by_id(tmp_path: Path):
    first = pd.DataFrame(
        {
            "ID": ["2026_1_2", "2026_1_3", "2026_2_3"],
            "Pred": [0.2, 0.4, 0.6],
        }
    )
    second = pd.DataFrame(
        {
            "ID": ["2026_2_3", "2026_1_2", "2026_1_3"],
            "Pred": [0.9, 0.3, 0.5],
        }
    )
    path_a = tmp_path / "a.csv"
    path_b = tmp_path / "b.csv"
    first.to_csv(path_a, index=False)
    second.to_csv(path_b, index=False)

    result = ensemble_submissions([path_a, path_b], weights=[0.25, 0.75], method="prob_mean")

    expected = pd.Series(
        [0.25 * 0.2 + 0.75 * 0.3, 0.25 * 0.4 + 0.75 * 0.5, 0.25 * 0.6 + 0.75 * 0.9],
        index=["2026_1_2", "2026_1_3", "2026_2_3"],
    )
    actual = result.set_index("ID")["Pred"]

    assert list(result["ID"]) == ["2026_1_2", "2026_1_3", "2026_2_3"]
    assert np.allclose(actual.loc[expected.index].to_numpy(), expected.to_numpy())
