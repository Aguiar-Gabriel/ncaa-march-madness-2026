from types import SimpleNamespace
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_metastack_notebook_exact as runner


def test_resolve_variants_defaults_to_best_variant():
    variants = runner.resolve_variants(SimpleNamespace(all_variants=False, variant=None))

    assert [variant.name for variant in variants] == ["extra_trees_stack"]


def test_build_comparison_table_handles_missing_baseline():
    summaries = [
        pd.DataFrame(
            [
                {
                    "variant": "extra_trees_stack",
                    "description": "test",
                    "pseudo_s2_brier": 0.16,
                    "oof_model_skill": 0.15,
                    "stage1_skill_no_override": float("nan"),
                    "stage1_skill_with_override": float("nan"),
                }
            ]
        ),
        pd.DataFrame(
            [
                {
                    "variant": "recent_decay",
                    "description": "test",
                    "pseudo_s2_brier": 0.17,
                    "oof_model_skill": 0.14,
                    "stage1_skill_no_override": float("nan"),
                    "stage1_skill_with_override": float("nan"),
                }
            ]
        ),
    ]

    comparison = runner.build_comparison_table(summaries)

    assert list(comparison["variant"]) == ["extra_trees_stack", "recent_decay"]
    assert comparison["delta_vs_baseline_pseudo_s2"].isna().all()
    assert comparison["delta_vs_baseline_oof"].isna().all()


def test_apply_variant_injects_extra_trees_and_features():
    cells = [
        (1, "from sklearn.ensemble import HistGradientBoostingClassifier"),
        (
            6,
            "\n".join(
                [
                    "_EXPLICIT_FEATURES = [",
                    "    'diff_elo',",
                    "]",
                    "# Keep only columns that actually exist in TRAIN_FEAT (graceful fallback)",
                    "LEAGUE_DECAY = {0: 0.90, 1: 0.93}  # v9: higher decay = more weight on recent seasons",
                    "def make_model_suite():",
                    "    models = {}",
                    "    if HAS_XGB:",
                    "        return models",
                ]
            ),
        ),
    ]

    variant = runner.VARIANTS["feature_plus_all_with_et"]
    transformed = runner.apply_variant(cells, variant, runner.OUTPUT_ROOT / "test")
    cell1 = dict(transformed)[1]
    cell6 = dict(transformed)[6]

    assert "ExtraTreesClassifier" in cell1
    assert "_EXTRA_EXPLICIT_FEATURES" in cell6
    assert "diff_neutral_win_pct" in cell6
    assert "models['extra_trees']" in cell6
    assert "LEAGUE_DECAY = {0: 0.92, 1: 0.95}" in cell6
