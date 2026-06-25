from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
OUTPUT_DIR = ARTIFACTS / "storytelling_aula_2026"

COLORS = {
    "hybrid": "#1d4ed8",
    "metastack": "#0f766e",
    "goto": "#d97706",
    "main": "#0f172a",
    "accent": "#be123c",
    "muted": "#64748b",
    "good": "#15803d",
    "bad": "#b91c1c",
    "panel": "#f8fafc",
}


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def summary_row(filename: str, gender: str) -> pd.Series:
    df = load_csv(ARTIFACTS / filename)
    row = df[(df["gender"] == gender) & (df["model"] == "blend_calibrated")]
    if row.empty:
        raise ValueError(f"Missing blend_calibrated row in {filename} for {gender}")
    return row.iloc[0]


def component_row(filename: str, component: str, subset: str = "ALL") -> pd.Series:
    df = load_csv(ARTIFACTS / filename)
    row = df[(df["subset"] == subset) & (df["component"] == component)]
    if row.empty:
        raise ValueError(f"Missing {component} in {filename} for subset={subset}")
    return row.iloc[0]


def fmt(value: float) -> str:
    return f"{value:.3f}"


def build_storytelling_metrics() -> dict[str, pd.DataFrame]:
    trajectory_specs = [
        ("1", "Baseline", "best_summary_baseline_lgb_cat_lr.csv", "LGB + CAT + LR calibrado"),
        ("2", "Advanced features", "best_summary_advanced_features.csv", "Mais features, pior ALL"),
        ("3", "Optuna men", "best_summary_advanced_features_optuna.csv", "Recupera parte da queda"),
        ("4", "Sym aug", "best_summary_advanced_sym_aug.csv", "Primeira melhora clara"),
        ("5", "Gender split", "best_summary_hybrid_m_advanced_sym_aug__w_baseline_sym_aug.csv", "M avancado, W simples"),
        ("6", "Women GLM path", "best_summary_hybrid_m_advanced_sym_aug__w_baseline_sym_aug_glm.csv", "GLM so onde ajudou"),
        ("7", "Final hybrid", "best_summary_hybrid_m_advanced_sym_aug_glm__w_baseline_sym_aug_glm.csv", "Melhor ALL"),
        ("8", "Metastack", "best_summary_metastack_reference.csv", "Trilho paralelo"),
    ]
    trajectory_rows = []
    baseline_all = summary_row("best_summary_baseline_lgb_cat_lr.csv", "ALL")["logloss"]
    for order, label, filename, note in trajectory_specs:
        row = summary_row(filename, "ALL")
        trajectory_rows.append(
            {
                "section": "trajectory",
                "order": int(order),
                "label": label,
                "filename": filename,
                "logloss_all": float(row["logloss"]),
                "delta_vs_baseline": float(row["logloss"] - baseline_all),
                "note": note,
            }
        )
    trajectory = pd.DataFrame(trajectory_rows)

    gender_steps = ["Baseline", "Advanced", "Optuna", "Chosen sym aug", "Chosen GLM", "Final hybrid"]
    men_values = [
        float(summary_row("best_summary_baseline_lgb_cat_lr.csv", "M")["logloss"]),
        float(summary_row("best_summary_advanced_features.csv", "M")["logloss"]),
        float(summary_row("best_summary_advanced_features_optuna.csv", "M")["logloss"]),
        float(summary_row("best_summary_advanced_sym_aug.csv", "M")["logloss"]),
        float(summary_row("best_summary_advanced_sym_aug_glm.csv", "M")["logloss"]),
        float(summary_row("best_summary_hybrid_m_advanced_sym_aug_glm__w_baseline_sym_aug_glm.csv", "M")["logloss"]),
    ]
    women_values = [
        float(summary_row("best_summary_baseline_lgb_cat_lr.csv", "W")["logloss"]),
        float(summary_row("best_summary_advanced_features.csv", "W")["logloss"]),
        float(summary_row("best_summary_advanced_features_optuna.csv", "W")["logloss"]),
        float(summary_row("best_summary_baseline_sym_aug.csv", "W")["logloss"]),
        float(summary_row("best_summary_hybrid_m_advanced_sym_aug__w_baseline_sym_aug_glm.csv", "W")["logloss"]),
        float(summary_row("best_summary_hybrid_m_advanced_sym_aug_glm__w_baseline_sym_aug_glm.csv", "W")["logloss"]),
    ]
    gender_rows = []
    for idx, step in enumerate(gender_steps):
        gender_rows.append({"section": "gender_tracks", "gender": "M", "step": step, "logloss": men_values[idx]})
        gender_rows.append({"section": "gender_tracks", "gender": "W", "step": step, "logloss": women_values[idx]})
    gender_tracks = pd.DataFrame(gender_rows)

    holdout_rows = []
    for season in (2024, 2025):
        filename = f"goto_real_backtest/component_summary_{season}.csv"
        holdout_rows.extend(
            [
                {
                    "section": "holdout_components",
                    "season": season,
                    "component": "Hybrid",
                    "logloss": float(component_row(filename, "Pred_hybrid")["logloss"]),
                },
                {
                    "section": "holdout_components",
                    "season": season,
                    "component": "Metastack",
                    "logloss": float(component_row(filename, "Pred_metastack")["logloss"]),
                },
                {
                    "section": "holdout_components",
                    "season": season,
                    "component": "Goto",
                    "logloss": float(component_row(filename, "Pred_goto_best")["logloss"]),
                },
            ]
        )
    holdout_components = pd.DataFrame(holdout_rows)

    weight_rows = []

    exact_2024 = load_csv(ARTIFACTS / "goto_real_backtest/best_weight_summary_2024.csv").iloc[0]
    weight_rows.append(
        {
            "section": "blend_weights",
            "scenario": "2024 exact",
            "method": str(exact_2024["method"]),
            "logloss": float(exact_2024["logloss"]),
            "goto": 0.22,
            "hybrid": 0.78,
            "metastack": 0.0,
            "note": "Hybrid dominou",
        }
    )

    exact_2025 = load_csv(ARTIFACTS / "goto_real_backtest/best_weight_summary_2025.csv").iloc[0]
    weight_rows.append(
        {
            "section": "blend_weights",
            "scenario": "2025 exact",
            "method": str(exact_2025["method"]),
            "logloss": float(exact_2025["logloss"]),
            "goto": 0.43,
            "hybrid": 0.0,
            "metastack": 0.57,
            "note": "Goto + metastack",
        }
    )

    robust_2yr = load_csv(ARTIFACTS / "goto_real_backtest/best_weight_summary_2024_2025_combined.csv").iloc[0]
    weight_rows.append(
        {
            "section": "blend_weights",
            "scenario": "2024+2025 robust",
            "method": str(robust_2yr["method"]),
            "logloss": float(robust_2yr["logloss"]),
            "goto": float(robust_2yr["w_goto"]),
            "hybrid": float(robust_2yr["w_hybrid"]),
            "metastack": float(robust_2yr["w_metastack"]),
            "note": "Default do dia 15",
        }
    )

    proxy_multi = load_csv(ARTIFACTS / "goto_multiyear_backtest/best_weight_summary_multiyear.csv").iloc[0]
    weight_rows.append(
        {
            "section": "blend_weights",
            "scenario": "2019+2025 proxy",
            "method": str(proxy_multi["method"]),
            "logloss": float(proxy_multi["logloss"]),
            "goto": float(proxy_multi["w_a"]),
            "hybrid": float(proxy_multi["w_b"]),
            "metastack": 0.0,
            "note": "538 para 2019-2023",
        }
    )
    blend_weights = pd.DataFrame(weight_rows)

    return {
        "trajectory": trajectory,
        "gender_tracks": gender_tracks,
        "holdout_components": holdout_components,
        "blend_weights": blend_weights,
    }


def save_metrics_table(metrics: dict[str, pd.DataFrame]) -> None:
    combined = pd.concat(metrics.values(), ignore_index=True, sort=False)
    combined.to_csv(OUTPUT_DIR / "storytelling_metrics.csv", index=False)


def style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")


def plot_trajectory(trajectory: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(13, 7))
    base = trajectory[trajectory["label"] != "Metastack"].copy()
    meta = trajectory[trajectory["label"] == "Metastack"].copy()

    x = np.arange(len(base))
    ax.plot(x, base["logloss_all"], color=COLORS["main"], linewidth=2.5, marker="o", markersize=8)

    for idx, row in base.iterrows():
        xpos = int(row["order"]) - 1
        delta = row["delta_vs_baseline"]
        color = COLORS["good"] if delta < 0 else COLORS["bad"]
        ax.scatter([xpos], [row["logloss_all"]], color=color, s=80, zorder=3)
        ax.text(xpos, row["logloss_all"] + 0.0007, fmt(row["logloss_all"]), ha="center", va="bottom", fontsize=10)
        ax.text(
            xpos,
            row["logloss_all"] + 0.0048,
            row["note"],
            ha="center",
            va="bottom",
            fontsize=9,
            color=COLORS["muted"],
        )

    meta_x = len(base) - 0.15
    meta_y = float(meta["logloss_all"].iloc[0])
    ax.scatter([meta_x], [meta_y], color=COLORS["accent"], s=120, marker="D", zorder=4)
    ax.text(meta_x, meta_y - 0.0028, f"Metastack\n{fmt(meta_y)}", ha="center", va="top", fontsize=10, color=COLORS["accent"])

    ax.set_xticks(x)
    ax.set_xticklabels(base["label"], rotation=0)
    ax.set_ylabel("Log-loss ALL (menor e melhor)")
    style_axes(ax)
    ax.set_ylim(0.469, 0.4895)
    fig.suptitle("Jornada do pipeline: de baseline ao hybrid final", x=0.07, y=0.98, ha="left", fontsize=16, fontweight="bold")
    fig.text(
        0.07,
        0.94,
        "Cada ponto usa validacao temporal por Season; o metastack fica como trilho paralelo no fim.",
        fontsize=10,
        color=COLORS["muted"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(OUTPUT_DIR / "01_trajetoria_pipeline.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_gender_tracks(gender_tracks: pd.DataFrame) -> None:
    order = ["Baseline", "Advanced", "Optuna", "Chosen sym aug", "Chosen GLM", "Final hybrid"]
    men = gender_tracks[gender_tracks["gender"] == "M"].set_index("step").loc[order].reset_index()
    women = gender_tracks[gender_tracks["gender"] == "W"].set_index("step").loc[order].reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True)
    for ax, df, gender, color, subtitle in [
        (axes[0], men, "Men", COLORS["hybrid"], "Features avancadas + GLM ajudaram"),
        (axes[1], women, "Women", COLORS["accent"], "Pipeline simples venceu o avancado"),
    ]:
        x = np.arange(len(order))
        ax.plot(x, df["logloss"], color=color, linewidth=2.5, marker="o", markersize=8)
        for idx, row in df.iterrows():
            ax.scatter([idx], [row["logloss"]], color=color, s=80, zorder=3)
            ax.text(idx, row["logloss"] + 0.0015, fmt(row["logloss"]), ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=25, ha="right")
        ax.set_title(f"{gender}\n{subtitle}", fontsize=13, fontweight="bold")
        ax.set_ylabel("Log-loss")
        style_axes(ax)

    axes[0].set_ylim(0.529, 0.582)
    axes[1].set_ylim(0.412, 0.437)
    fig.suptitle("Por que separamos as trilhas por genero", x=0.06, ha="left", fontsize=16, fontweight="bold")
    fig.text(
        0.06,
        0.93,
        "Homens melhoraram com complexidade; mulheres ganharam quando voltamos para uma base mais simples e calibrada.",
        fontsize=10,
        color=COLORS["muted"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUTPUT_DIR / "02_trilhas_por_genero.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_holdout_components(holdout_components: pd.DataFrame) -> None:
    seasons = [2024, 2025]
    components = ["Hybrid", "Metastack", "Goto"]
    colors = [COLORS["hybrid"], COLORS["metastack"], COLORS["goto"]]

    fig, ax = plt.subplots(figsize=(12, 6.5))
    x = np.arange(len(seasons))
    width = 0.22

    for offset, component, color in zip([-width, 0, width], components, colors):
        subset = holdout_components[holdout_components["component"] == component].set_index("season").loc[seasons]
        ax.bar(x + offset, subset["logloss"], width=width, color=color, label=component)
        for xpos, value in zip(x + offset, subset["logloss"]):
            ax.text(xpos, value + 0.006, fmt(value), ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels([str(season) for season in seasons])
    ax.set_ylabel("Log-loss ALL (menor e melhor)")
    style_axes(ax)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.set_ylim(0.34, 0.64)
    fig.suptitle(
        "Backtest exato 2024/2025: nenhum sinal vence sozinho em todos os anos",
        x=0.06,
        y=0.98,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.06,
        0.94,
        "2024 favoreceu mais o hybrid; 2025 aproximou hybrid, metastack e goto. Por isso o blend robusto fez sentido.",
        fontsize=10,
        color=COLORS["muted"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(OUTPUT_DIR / "03_componentes_holdout_2024_2025.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_blend_weights(blend_weights: pd.DataFrame) -> None:
    rows = blend_weights.copy()
    rows = rows.set_index("scenario").loc[
        ["2024 exact", "2025 exact", "2024+2025 robust", "2019+2025 proxy"]
    ].reset_index()

    fig, ax = plt.subplots(figsize=(12.5, 6.5))
    y = np.arange(len(rows))

    ax.barh(y, rows["goto"], color=COLORS["goto"], label="Goto")
    ax.barh(y, rows["hybrid"], left=rows["goto"], color=COLORS["hybrid"], label="Hybrid")
    ax.barh(y, rows["metastack"], left=rows["goto"] + rows["hybrid"], color=COLORS["metastack"], label="Metastack")

    for idx, row in rows.iterrows():
        ax.text(1.02, idx, f"{row['method']} | LL={row['logloss']:.3f} | {row['note']}", va="center", fontsize=10, color=COLORS["muted"])
        if row["goto"] > 0.08:
            ax.text(row["goto"] / 2, idx, f"{int(round(row['goto'] * 100))}%", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
        if row["hybrid"] > 0.08:
            ax.text(row["goto"] + row["hybrid"] / 2, idx, f"{int(round(row['hybrid'] * 100))}%", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
        if row["metastack"] > 0.08:
            ax.text(row["goto"] + row["hybrid"] + row["metastack"] / 2, idx, f"{int(round(row['metastack'] * 100))}%", ha="center", va="center", color="white", fontsize=10, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(rows["scenario"])
    ax.set_xlim(0, 1.28)
    ax.set_xlabel("Peso no blend")
    style_axes(ax)
    ax.legend(frameon=False, ncol=3, loc="lower right")
    ax.invert_yaxis()
    fig.suptitle("Como os pesos mudaram por cenario historico", x=0.07, y=0.98, ha="left", fontsize=16, fontweight="bold")
    fig.text(
        0.07,
        0.94,
        "A decisao final foi usar o peso robusto de 2 anos, nao o ano mais agressivo isolado. Proxy usa 538 em 2019-2023.",
        fontsize=10,
        color=COLORS["muted"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(OUTPUT_DIR / "04_pesos_blend.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def add_box(ax: plt.Axes, xy: tuple[float, float], width: float, height: float, title: str, lines: list[str], color: str) -> None:
    box = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=color,
        edgecolor="none",
        alpha=0.98,
    )
    ax.add_patch(box)
    ax.text(xy[0] + 0.02, xy[1] + height - 0.06, title, fontsize=12, fontweight="bold", color="white", va="top")
    ax.text(xy[0] + 0.02, xy[1] + height - 0.12, "\n".join(lines), fontsize=10, color="white", va="top")


def plot_bracket_day_plan() -> None:
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(0.03, 0.95, "Bracket Day (15/03/2026): o que vamos fazer", fontsize=18, fontweight="bold", color=COLORS["main"], va="top")
    ax.text(
        0.03,
        0.90,
        "Ate aqui otimizamos o modelo. No dia 15 a operacao vira: regenerar, comparar, subir as tentativas certas.",
        fontsize=11,
        color=COLORS["muted"],
        va="top",
    )

    add_box(
        ax,
        (0.03, 0.58),
        0.18,
        0.22,
        "1. Hybrid",
        ["Rodar o melhor pipeline", "com seeds oficiais", "e salvar a submissao base"],
        COLORS["hybrid"],
    )
    add_box(
        ax,
        (0.25, 0.58),
        0.18,
        0.22,
        "2. Metastack",
        ["Regenerar o runner", "de referencia", "e manter como diversificacao"],
        COLORS["metastack"],
    )
    add_box(
        ax,
        (0.47, 0.58),
        0.18,
        0.22,
        "3. Goto",
        ["Baixar as tabelas publicas", "gerar o goto 2026", "e checar massa em 0.5"],
        COLORS["goto"],
    )
    add_box(
        ax,
        (0.69, 0.58),
        0.26,
        0.22,
        "4. Compare candidatos",
        ["Robust 2yr logit", "Simple goto+hybrid", "Aggressive 2025 goto+metastack"],
        COLORS["main"],
    )

    for start, end in [(0.21, 0.25), (0.43, 0.47), (0.65, 0.69)]:
        ax.annotate("", xy=(end, 0.69), xytext=(start, 0.69), arrowprops=dict(arrowstyle="->", color="#94a3b8", lw=2))

    add_box(
        ax,
        (0.03, 0.18),
        0.44,
        0.24,
        "Submissao recomendada",
        [
            "1) candidate_robust_2yr_logit_2026.csv",
            "2) candidate_simple_2yr_goto_hybrid_logit_2026.csv",
            "3) candidate_aggressive_2025_goto_metastack_prob_2026.csv",
        ],
        "#334155",
    )
    add_box(
        ax,
        (0.52, 0.18),
        0.43,
        0.24,
        "Mensagem para a aula",
        [
            "Nao apostamos em um unico ano.",
            "Nao apostamos em um unico sinal.",
            "Fomos de feature engineering -> calibracao ->",
            "blend robusto -> plano operacional de deadline.",
        ],
        "#7c2d12",
    )

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "05_plano_bracket_day.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics = build_storytelling_metrics()
    save_metrics_table(metrics)
    plot_trajectory(metrics["trajectory"])
    plot_gender_tracks(metrics["gender_tracks"])
    plot_holdout_components(metrics["holdout_components"])
    plot_blend_weights(metrics["blend_weights"])
    plot_bracket_day_plan()
    print(f"Storytelling assets saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
