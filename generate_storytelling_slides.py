from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
OUT = ARTIFACTS / "storytelling_aula_2026_detalhado"

COLORS = {
    "ink": "#172033",
    "muted": "#5e6b84",
    "bg": "#f5f1e8",
    "paper": "#fffdf8",
    "blue": "#1f4ed8",
    "teal": "#0f766e",
    "orange": "#d97706",
    "red": "#be123c",
    "green": "#15803d",
    "gold": "#b45309",
    "line": "#d7d2c7",
    "soft_blue": "#dbeafe",
    "soft_teal": "#ccfbf1",
    "soft_orange": "#ffedd5",
    "soft_red": "#ffe4e6",
    "soft_green": "#dcfce7",
}


def read_best_summary(filename: str, gender: str) -> float:
    import pandas as pd

    df = pd.read_csv(ARTIFACTS / filename)
    row = df[(df["gender"] == gender) & (df["model"] == "blend_calibrated")].iloc[0]
    return float(row["logloss"])


def read_component(filename: str, subset: str, component: str) -> float:
    import pandas as pd

    df = pd.read_csv(ARTIFACTS / filename)
    row = df[(df["subset"] == subset) & (df["component"] == component)].iloc[0]
    return float(row["logloss"])


def setup_slide(title: str, subtitle: str):
    fig = plt.figure(figsize=(16, 9), facecolor=COLORS["bg"])
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.add_patch(Rectangle((0, 0.92), 1, 0.08, color=COLORS["paper"], ec="none"))
    ax.text(0.05, 0.955, title, fontsize=24, fontweight="bold", color=COLORS["ink"], va="center")
    ax.text(0.05, 0.915, subtitle, fontsize=12, color=COLORS["muted"], va="center")
    return fig, ax


def add_card(ax, xy, wh, title, lines, facecolor, title_color=None, body_color=None):
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor="none",
    )
    ax.add_patch(patch)
    tcolor = title_color or COLORS["ink"]
    bcolor = body_color or COLORS["ink"]
    ax.text(x + 0.02, y + h - 0.04, title, fontsize=14, fontweight="bold", color=tcolor, va="top")
    ax.text(x + 0.02, y + h - 0.09, "\n".join(lines), fontsize=11.5, color=bcolor, va="top")


def add_metric_bar(ax, x, y, width, height, label, value, vmin, vmax, color, suffix=""):
    frac = 0 if vmax == vmin else max(0, min(1, (value - vmin) / (vmax - vmin)))
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.004,rounding_size=0.01", facecolor="#ece7dd", edgecolor="none"))
    ax.add_patch(FancyBboxPatch((x, y), width * frac, height, boxstyle="round,pad=0.004,rounding_size=0.01", facecolor=color, edgecolor="none"))
    ax.text(x, y + height + 0.015, label, fontsize=11, color=COLORS["ink"], va="bottom")
    ax.text(x + width, y + height / 2, f"{value:.4f}{suffix}", fontsize=12, color=COLORS["ink"], va="center", ha="right", fontweight="bold")


def add_before_after(ax, x, y, width, label, before, after, source_before, source_after, better="down"):
    scale_min = min(before, after) - 0.005
    scale_max = max(before, after) + 0.005
    ax.text(x, y + 0.13, label, fontsize=13, fontweight="bold", color=COLORS["ink"])
    add_metric_bar(ax, x, y + 0.07, width, 0.02, f"Antes ({source_before})", before, scale_min, scale_max, COLORS["red"])
    add_metric_bar(ax, x, y, width, 0.02, f"Depois ({source_after})", after, scale_min, scale_max, COLORS["green"])
    improved = after < before if better == "down" else after > before
    delta = abs(after - before)
    sign = "-" if improved else "+"
    delta_color = COLORS["green"] if improved else COLORS["red"]
    ax.text(x + width + 0.02, y + 0.035, f"{sign}{delta:.4f}", fontsize=13, color=delta_color, fontweight="bold", va="center")


def add_source_chip(ax, x, y, text, color):
    ax.add_patch(FancyBboxPatch((x, y), 0.22, 0.045, boxstyle="round,pad=0.008,rounding_size=0.018", facecolor=color, edgecolor="none"))
    ax.text(x + 0.012, y + 0.022, text, fontsize=10.5, color=COLORS["ink"], va="center")


def slide_00_opening():
    fig, ax = setup_slide(
        "Da baseline ao plano do bracket day",
        "Uma versao mais didatica: o que testamos, por que funcionou e de onde cada estrategia saiu.",
    )

    add_card(
        ax,
        (0.05, 0.57),
        (0.27, 0.22),
        "Ponto de partida",
        [
            "Baseline calibrado com validacao temporal por Season.",
            "Sem split aleatorio. Sem misturar homens e mulheres.",
            "Score inicial ALL: 0.4805.",
        ],
        COLORS["soft_blue"],
    )
    add_card(
        ax,
        (0.37, 0.57),
        (0.27, 0.22),
        "As 3 viradas que realmente ajudaram",
        [
            "1. Symmetric augmentation.",
            "2. GLM Bradley-Terry Quality.",
            "3. Blend com sinal externo tipo goto.",
        ],
        COLORS["soft_green"],
    )
    add_card(
        ax,
        (0.69, 0.57),
        (0.26, 0.22),
        "A tese da aula",
        [
            "Nao foi uma historia de empilhar truques.",
            "Foi uma historia de validacao correta,",
            "sinais ortogonais e disciplina de deadline.",
        ],
        COLORS["soft_orange"],
    )

    add_card(
        ax,
        (0.05, 0.23),
        (0.90, 0.22),
        "Roteiro",
        [
            "1. O baseline e a regra metodologica do projeto.",
            "2. O momento em que percebemos que mais features nao era a resposta.",
            "3. Por que o split por genero foi necessario.",
            "4. Como o sym aug corrigiu vies de ordenacao.",
            "5. Como o GLM do 1st place entrou no pipeline.",
            "6. Como o goto/mercado virou um sinal complementar.",
            "7. O que exatamente vamos fazer no dia 15/03/2026.",
        ],
        COLORS["paper"],
    )

    fig.savefig(OUT / "00_abertura.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def slide_01_method():
    fig, ax = setup_slide(
        "Slide 1 - A regra que sustentou tudo",
        "Antes de falar de tecnicas, vale mostrar o que a gente nao abriu mao.",
    )

    add_card(
        ax,
        (0.05, 0.55),
        (0.27, 0.28),
        "Validacao",
        [
            "GroupKFold por Season.",
            "Nada de split aleatorio.",
            "Cada experimento precisava sobreviver",
            "a um cenario temporalmente seguro.",
        ],
        COLORS["soft_blue"],
    )
    add_card(
        ax,
        (0.37, 0.55),
        (0.27, 0.28),
        "Metricas",
        [
            "A principal foi log-loss.",
            "Brier ficou como apoio.",
            "A calibracao isotonic foi importante",
            "para transformar score em probabilidade.",
        ],
        COLORS["soft_teal"],
    )
    add_card(
        ax,
        (0.69, 0.55),
        (0.26, 0.28),
        "Modelagem",
        [
            "Pipelines separados para M e W.",
            "Submissoes sempre no formato ID,Pred.",
            "Clipping de probabilidade no final.",
        ],
        COLORS["soft_orange"],
    )

    base_all = read_best_summary("best_summary_baseline_lgb_cat_lr.csv", "ALL")
    hybrid_all = read_best_summary("best_summary_hybrid_m_advanced_sym_aug_glm__w_baseline_sym_aug_glm.csv", "ALL")

    add_card(
        ax,
        (0.05, 0.18),
        (0.90, 0.24),
        "Mensagem para explicar em sala",
        [
            f"Nosso baseline calibrado abriu em {base_all:.4f} ALL e o hybrid final fechou em {hybrid_all:.4f}.",
            "Esse ganho so faz sentido porque a avaliacao ficou consistente do comeco ao fim.",
            "Sem essa base metodologica, qualquer melhoria posterior poderia ser ilusao de validacao.",
        ],
        COLORS["paper"],
    )

    fig.savefig(OUT / "01_regra_metodologica.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def slide_02_more_features():
    fig, ax = setup_slide(
        "Slide 2 - O primeiro aprendizado forte: mais features nao bastam",
        "Foi importante mostrar uma decisao que nao veio de brilhantismo, veio de observar quando a complexidade atrapalhou.",
    )

    baseline_m = read_best_summary("best_summary_baseline_lgb_cat_lr.csv", "M")
    advanced_m = read_best_summary("best_summary_advanced_features.csv", "M")
    baseline_w = read_best_summary("best_summary_baseline_lgb_cat_lr.csv", "W")
    advanced_w = read_best_summary("best_summary_advanced_features.csv", "W")

    add_source_chip(ax, 0.05, 0.84, "Origem: experimento proprio", COLORS["soft_blue"])

    add_card(
        ax,
        (0.05, 0.57),
        (0.40, 0.20),
        "Hipotese",
        [
            "Se colocarmos mais estatisticas de contexto,",
            "forca de tabela, pace, coach e interacoes,",
            "o modelo deve capturar matchups mais ricos.",
        ],
        COLORS["paper"],
    )
    add_card(
        ax,
        (0.50, 0.57),
        (0.45, 0.20),
        "O que aconteceu",
        [
            "No masculino, o ganho foi pequeno.",
            "No feminino, piorou claramente.",
            "Isso nos empurrou para a ideia de pipelines diferentes por genero.",
        ],
        COLORS["soft_red"],
    )

    add_before_after(ax, 0.08, 0.33, 0.28, "Men", baseline_m, advanced_m, "baseline", "advanced")
    add_before_after(ax, 0.55, 0.33, 0.28, "Women", baseline_w, advanced_w, "baseline", "advanced")

    add_card(
        ax,
        (0.05, 0.08),
        (0.90, 0.16),
        "Como explicar",
        [
            "Esse slide e bom porque mostra maturidade experimental: a gente nao ficou apaixonado pela complexidade.",
            "A leitura foi simples: a mesma estrategia nao generalizava para os dois lados do problema.",
        ],
        COLORS["soft_orange"],
    )

    fig.savefig(OUT / "02_mais_features_nao_bastam.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def slide_03_gender_split():
    fig, ax = setup_slide(
        "Slide 3 - Quando a estrategia virou gender-specific",
        "A virada aqui nao foi uma feature nova; foi aceitar que o melhor caminho era diferente para M e W.",
    )

    hybrid_bad = read_best_summary("best_summary_hybrid_m_advanced_features_optuna__w_baseline_lgb_cat_lr.csv", "ALL")
    hybrid_good = read_best_summary("best_summary_hybrid_m_advanced_features_optuna__w_baseline_sym_aug.csv", "ALL")
    final_hybrid = read_best_summary("best_summary_hybrid_m_advanced_sym_aug_glm__w_baseline_sym_aug_glm.csv", "ALL")

    add_source_chip(ax, 0.05, 0.84, "Origem: observacao dos proprios folds", COLORS["soft_green"])

    add_card(
        ax,
        (0.05, 0.56),
        (0.27, 0.22),
        "Insight",
        [
            "Masculino aceitava mais elaboracao.",
            "Feminino respondia melhor a uma base mais simples.",
            "O pipeline final precisou refletir isso.",
        ],
        COLORS["soft_teal"],
    )
    add_card(
        ax,
        (0.37, 0.56),
        (0.27, 0.22),
        "Decisao",
        [
            "Men: trilha avancada.",
            "Women: trilha baseline/sym_aug/GLM.",
            "Blendar os dois em vez de forcar um config unico.",
        ],
        COLORS["soft_blue"],
    )
    add_card(
        ax,
        (0.69, 0.56),
        (0.26, 0.22),
        "Efeito",
        [
            f"Hybrid sem esse cuidado: {hybrid_bad:.4f}",
            f"Primeiro hybrid mais consciente: {hybrid_good:.4f}",
            f"Hybrid final: {final_hybrid:.4f}",
        ],
        COLORS["soft_green"],
    )

    add_before_after(ax, 0.08, 0.30, 0.32, "ALL - de um hybrid ingenuo para o gender split", hybrid_bad, hybrid_good, "hibrido sem ajuste", "gender split")

    add_card(
        ax,
        (0.50, 0.22),
        (0.42, 0.18),
        "Como explicar",
        [
            "Esse e um slide de humildade estatistica.",
            "Em vez de procurar um modelo universal, a gente deixou os dados mostrarem que os regimes eram diferentes.",
        ],
        COLORS["paper"],
    )

    fig.savefig(OUT / "03_gender_specific.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def slide_04_sym_aug():
    fig, ax = setup_slide(
        "Slide 4 - Symmetric augmentation: a melhoria mais limpa de explicar",
        "Talvez seja o melhor slide didatico da aula, porque a motivacao e intuitiva e o ganho aparece em ambos os generos.",
    )

    men_before = read_best_summary("best_summary_advanced_features_optuna.csv", "M")
    men_after = read_best_summary("best_summary_advanced_sym_aug.csv", "M")
    women_before = read_best_summary("best_summary_baseline_lgb_cat_lr.csv", "W")
    women_after = read_best_summary("best_summary_baseline_sym_aug.csv", "W")

    add_source_chip(ax, 0.05, 0.84, "Origem: notebook publico elo-massey-ordinals-four-factors-ensemble", COLORS["soft_orange"])

    add_card(
        ax,
        (0.05, 0.57),
        (0.44, 0.22),
        "Qual era o problema",
        [
            "A submissao sempre ordena o matchup pelo menor TeamID.",
            "Sem cuidado, o modelo pode aprender um vies espurio",
            "ligado a essa ordenacao, nao a forca real dos times.",
        ],
        COLORS["paper"],
    )
    add_card(
        ax,
        (0.53, 0.57),
        (0.42, 0.22),
        "O que a tecnica faz",
        [
            "Duplica cada linha trocando T1/T2.",
            "Features diferenciais mudam de sinal.",
            "Probabilidades tipo EloWinProb viram 1-p.",
            "O target tambem e invertido.",
        ],
        COLORS["soft_blue"],
    )

    add_before_after(ax, 0.08, 0.31, 0.32, "Men", men_before, men_after, "advanced optuna", "advanced + sym aug")
    add_before_after(ax, 0.54, 0.31, 0.32, "Women", women_before, women_after, "baseline", "baseline + sym aug")

    add_card(
        ax,
        (0.05, 0.08),
        (0.90, 0.15),
        "Como explicar",
        [
            "Esse ganho foi convincente porque a historia causal faz sentido: a tecnica remove um atalho ruim do problema.",
            "Nao foi uma feature 'magica'; foi uma correcao de representacao do dataset.",
        ],
        COLORS["soft_green"],
    )

    fig.savefig(OUT / "04_symmetric_augmentation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def slide_05_glm():
    fig, ax = setup_slide(
        "Slide 5 - GLM Bradley-Terry Quality: a ideia que veio do 1st place 2025",
        "Aqui fica claro como a gente leu um notebook forte, extraiu so a parte defensavel e adaptou para o nosso pipeline.",
    )

    men_before = read_best_summary("best_summary_hybrid_m_advanced_sym_aug__w_baseline_sym_aug.csv", "M")
    men_after = read_best_summary("best_summary_hybrid_m_advanced_sym_aug_glm__w_baseline_sym_aug_glm.csv", "M")
    women_before = read_best_summary("best_summary_baseline_sym_aug.csv", "W")
    women_after = read_best_summary("best_summary_hybrid_m_advanced_sym_aug_glm__w_baseline_sym_aug_glm.csv", "W")

    add_source_chip(ax, 0.05, 0.84, "Origem: 2025-1st-place-solution-modeh7-2026-adaptation.ipynb", COLORS["soft_green"])

    add_card(
        ax,
        (0.05, 0.57),
        (0.40, 0.22),
        "Ideia",
        [
            "Estimar uma qualidade latente por time usando",
            "regressao de margem de pontos ao estilo Bradley-Terry.",
            "Em vez de atualizar sequencialmente como Elo,",
            "o GLM estima todas as forcas ao mesmo tempo.",
        ],
        COLORS["paper"],
    )
    add_card(
        ax,
        (0.50, 0.57),
        (0.45, 0.22),
        "Por que fazia sentido testar",
        [
            "Era uma feature so, nao uma refatoracao inteira.",
            "Trazia informacao complementar ao Elo.",
            "Tinha lastro em uma solucao realmente vencedora.",
        ],
        COLORS["soft_teal"],
    )

    add_before_after(ax, 0.08, 0.31, 0.32, "Men", men_before, men_after, "sym aug", "sym aug + GLM")
    add_before_after(ax, 0.54, 0.31, 0.32, "Women", women_before, women_after, "baseline sym aug", "baseline sym aug + GLM")

    add_card(
        ax,
        (0.05, 0.08),
        (0.90, 0.15),
        "Como explicar",
        [
            "Esse slide mostra bem a diferenca entre copiar uma solucao e aprender com ela.",
            "A gente nao trouxe tudo do 1st place; trouxe a parte barata, explicavel e que resistiu ao nosso backtest.",
        ],
        COLORS["soft_orange"],
    )

    fig.savefig(OUT / "05_glm_quality.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def slide_06_metastack():
    fig, ax = setup_slide(
        "Slide 6 - Metastack: o trilho paralelo para diversificar a submissao",
        "Esse slide e menos sobre uma tecnica vencedora isolada e mais sobre estrategia de portfolio.",
    )

    hybrid_all = read_best_summary("best_summary_hybrid_m_advanced_sym_aug_glm__w_baseline_sym_aug_glm.csv", "ALL")
    meta_all = read_best_summary("best_summary_metastack_reference.csv", "ALL")
    season_2025_hybrid = read_component("goto_real_backtest/component_summary_2025.csv", "ALL", "Pred_hybrid")
    season_2025_meta = read_component("goto_real_backtest/component_summary_2025.csv", "ALL", "Pred_metastack")

    add_source_chip(ax, 0.05, 0.84, "Origem: experimento interno de stacking temporal", COLORS["soft_blue"])

    add_card(
        ax,
        (0.05, 0.57),
        (0.27, 0.22),
        "Motivacao",
        [
            "Se dois pipelines erram de formas diferentes,",
            "nao preciso escolher um so.",
            "Posso carregar diversidade para o ensemble final.",
        ],
        COLORS["paper"],
    )
    add_card(
        ax,
        (0.37, 0.57),
        (0.27, 0.22),
        "O numero importante",
        [
            f"Hybrid principal: {hybrid_all:.4f}",
            f"Metastack reference: {meta_all:.4f}",
            "Ficaram proximos o suficiente",
            "para valer como rota paralela.",
        ],
        COLORS["soft_teal"],
    )
    add_card(
        ax,
        (0.69, 0.57),
        (0.26, 0.22),
        "Papel real",
        [
            "Nao virou o default sozinho.",
            "Virou componente de diversificacao.",
            "Especialmente util nas buscas com goto.",
        ],
        COLORS["soft_orange"],
    )

    add_before_after(ax, 0.08, 0.31, 0.32, "2025 exact holdout", season_2025_hybrid, season_2025_meta, "hybrid", "metastack")

    add_card(
        ax,
        (0.50, 0.20),
        (0.42, 0.19),
        "Como explicar",
        [
            "Esse slide ajuda a ensinar que competicao nao e so 'qual e o melhor modelo'.",
            "As vezes a pergunta certa e 'quais modelos me dao diversidade util para a decisao final?'.",
        ],
        COLORS["paper"],
    )

    fig.savefig(OUT / "06_metastack_trilho_paralelo.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def slide_07_goto():
    fig, ax = setup_slide(
        "Slide 7 - Goto / mercado: de onde veio o sinal externo",
        "Aqui o storytelling melhora quando a gente mostra que a ideia nao nasceu do nada: veio de uma winning solution publica e de dados externos publicos.",
    )

    goto_2024 = read_component("goto_real_backtest/component_summary_2024.csv", "ALL", "Pred_goto_best")
    hybrid_2024 = read_component("goto_real_backtest/component_summary_2024.csv", "ALL", "Pred_hybrid")
    goto_2025 = read_component("goto_real_backtest/component_summary_2025.csv", "ALL", "Pred_goto_best")
    hybrid_2025 = read_component("goto_real_backtest/component_summary_2025.csv", "ALL", "Pred_hybrid")

    add_source_chip(ax, 0.05, 0.84, "Origem: goto-conversion-winning-solution + tabelas publicas / 538", COLORS["soft_orange"])

    add_card(
        ax,
        (0.05, 0.57),
        (0.42, 0.22),
        "Hipotese",
        [
            "Mercado e forecasts publicos carregam informacao",
            "que o nosso modelo puro talvez nao capture.",
            "Se esse sinal for ortogonal, o blend pode melhorar.",
        ],
        COLORS["paper"],
    )
    add_card(
        ax,
        (0.52, 0.57),
        (0.43, 0.22),
        "O aprendizado importante",
        [
            "Nao era para substituir cegamente o modelo.",
            "Era para entrar como segundo sinal.",
            "Backtests de um ano so pareciam empurrar goto demais.",
        ],
        COLORS["soft_red"],
    )

    add_before_after(ax, 0.08, 0.31, 0.32, "2024 exact - Hybrid vs Goto", goto_2024, hybrid_2024, "goto", "hybrid")
    add_before_after(ax, 0.54, 0.31, 0.32, "2025 exact - Goto vs Hybrid", goto_2025, hybrid_2025, "goto", "hybrid")

    add_card(
        ax,
        (0.05, 0.08),
        (0.90, 0.15),
        "Como explicar",
        [
            "O melhor jeito de vender esse slide e dizer: o mercado nao matou o nosso modelo, ele mudou a camada da decisao.",
            "A decisao deixou de ser 'qual modelo usar' e virou 'como combinar sinais diferentes'.",
        ],
        COLORS["soft_green"],
    )

    fig.savefig(OUT / "07_goto_sinal_externo.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def slide_08_weights():
    fig, ax = setup_slide(
        "Slide 8 - A decisao de pesos: fugir do overfitting de um ano so",
        "Esse e o slide que fecha a parte analitica e abre o plano operacional.",
    )

    add_source_chip(ax, 0.05, 0.84, "Origem: holdout exato 2024/2025 + proxy multi-year", COLORS["soft_green"])

    add_card(
        ax,
        (0.05, 0.57),
        (0.28, 0.22),
        "2024 exact",
        [
            "Melhor blend: 22% goto + 78% hybrid.",
            "Mensagem: goto sozinho nao generaliza.",
        ],
        COLORS["soft_blue"],
    )
    add_card(
        ax,
        (0.36, 0.57),
        (0.28, 0.22),
        "2025 exact",
        [
            "Melhor blend: 43% goto + 57% metastack.",
            "Mensagem: um ano so convida a agressividade.",
        ],
        COLORS["soft_orange"],
    )
    add_card(
        ax,
        (0.67, 0.57),
        (0.28, 0.22),
        "Decisao final",
        [
            "Default do dia 15:",
            "38% goto, 45% hybrid, 17% metastack.",
            "Metodo: logit_mean.",
        ],
        COLORS["soft_green"],
    )

    add_card(
        ax,
        (0.05, 0.24),
        (0.43, 0.20),
        "Como explicar",
        [
            "Esse e o momento pedagogico central da aula:",
            "backtests em um ano mentem facil.",
            "A gente trocou o peso 'mais bonito' pelo peso mais robusto.",
        ],
        COLORS["paper"],
    )
    add_card(
        ax,
        (0.52, 0.24),
        (0.43, 0.20),
        "Frase boa para usar",
        [
            "\"A melhor decisao nao foi a mais agressiva; foi a que sobrevivia melhor quando o ano mudava.\"",
        ],
        COLORS["soft_red"],
    )

    fig.savefig(OUT / "08_decisao_de_pesos.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def slide_09_day15():
    fig, ax = setup_slide(
        "Slide 9 - O que vai acontecer no bracket day",
        "Depois da parte de modelagem, a apresentacao pode terminar mostrando que o processo ja esta operacionalizado.",
    )

    add_card(
        ax,
        (0.05, 0.57),
        (0.19, 0.22),
        "1. Rodar hybrid",
        [
            "Atualizar com os dados oficiais.",
            "Salvar a submissao base.",
        ],
        COLORS["soft_blue"],
    )
    add_card(
        ax,
        (0.28, 0.57),
        (0.19, 0.22),
        "2. Rodar metastack",
        [
            "Manter a rota paralela pronta.",
            "Checar se continua estavel.",
        ],
        COLORS["soft_teal"],
    )
    add_card(
        ax,
        (0.51, 0.57),
        (0.19, 0.22),
        "3. Baixar goto 2026",
        [
            "Consumir as tabelas publicas.",
            "Checar alias e massa em 0.5.",
        ],
        COLORS["soft_orange"],
    )
    add_card(
        ax,
        (0.74, 0.57),
        (0.21, 0.22),
        "4. Comparar candidatos",
        [
            "Robust 2yr.",
            "Simple goto+hybrid.",
            "Aggressive 2025.",
        ],
        COLORS["paper"],
    )

    add_card(
        ax,
        (0.05, 0.22),
        (0.42, 0.20),
        "Ordem recomendada de submissao",
        [
            "1. candidate_robust_2yr_logit_2026.csv",
            "2. candidate_simple_2yr_goto_hybrid_logit_2026.csv",
            "3. candidate_aggressive_2025_goto_metastack_prob_2026.csv",
        ],
        COLORS["soft_green"],
    )
    add_card(
        ax,
        (0.52, 0.22),
        (0.43, 0.20),
        "Fechamento da aula",
        [
            "A jornada foi: baseline -> correcao de vies ->",
            "feature interpretavel -> sinal externo ->",
            "blend robusto -> plano de execucao.",
        ],
        COLORS["soft_red"],
    )

    fig.savefig(OUT / "09_bracket_day.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_notes():
    notes = """# Aula: roteiro detalhado dos slides

Atualizado em `2026-03-13`.

## Ordem sugerida

1. `00_abertura.png`
2. `01_regra_metodologica.png`
3. `02_mais_features_nao_bastam.png`
4. `03_gender_specific.png`
5. `04_symmetric_augmentation.png`
6. `05_glm_quality.png`
7. `06_metastack_trilho_paralelo.png`
8. `07_goto_sinal_externo.png`
9. `08_decisao_de_pesos.png`
10. `09_bracket_day.png`

## Como conduzir

### 00_abertura
- abrir com a tese: nao foi uma corrida de truques, foi uma corrida de validacao e combinacao de sinais.

### 01_regra_metodologica
- explicar que toda melhoria so vale porque foi medida com validacao temporal por Season.
- reforcar que essa base metodologica segurou a historia inteira.

### 02_mais_features_nao_bastam
- usar como slide de honestidade experimental.
- mostrar que a primeira intuicao de "mais features" nao resolveu o problema todo.

### 03_gender_specific
- contar que o pipeline melhorou quando parou de tratar homens e mulheres como se o mesmo regime valesse para ambos.

### 04_symmetric_augmentation
- explicar o vies de ordenacao do TeamID.
- esse e o slide mais intuitivo para a turma.

### 05_glm_quality
- dizer que a estrategia veio do 1st place 2025, mas so trouxemos a parte barata e explicavel.
- bom slide para falar de leitura critica de solucoes publicas.

### 06_metastack_trilho_paralelo
- explicar portfolio de modelos: diversidade tambem e estrategia.

### 07_goto_sinal_externo
- contar a historia da winning solution publica e do uso de probabilidades externas.
- reforcar que o valor estava no blend, nao em abandonar o modelo proprio.

### 08_decisao_de_pesos
- esse slide fecha a parte analitica.
- mostrar porque a gente nao caiu na tentacao do peso mais agressivo de um ano so.

### 09_bracket_day
- terminar com operacao: o plano ja esta pronto para o dia 15.
"""
    (ROOT / "docs" / "aula-storytelling-detalhado-2026.md").write_text(notes, encoding="ascii")


def main():
    plt.rcParams["font.family"] = "DejaVu Sans"
    OUT.mkdir(parents=True, exist_ok=True)
    slide_00_opening()
    slide_01_method()
    slide_02_more_features()
    slide_03_gender_split()
    slide_04_sym_aug()
    slide_05_glm()
    slide_06_metastack()
    slide_07_goto()
    slide_08_weights()
    slide_09_day15()
    write_notes()
    print(f"Detailed storytelling slides saved to {OUT}")


if __name__ == "__main__":
    main()
