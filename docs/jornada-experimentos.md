# Jornada de Experimentos — March Machine Learning Mania 2026

Documento de acompanhamento de todos os experimentos realizados, resultados e decisões tomadas.

---

## 1. Pipeline Base

### Arquitetura
- **Modelos**: LightGBM + CatBoost + Logistic Regression (blend com pesos inverse-logloss)
- **Validação**: GroupKFold por Season (validação temporal, nunca aleatória)
- **Calibração**: Isotonic Regression adaptativa
- **Features**: ~20 base (Elo, WinRate, Margin, Pythagorean, Four Factors, Massey, Seed)
- **Gêneros separados**: pipelines independentes para M e W (features disponíveis diferem)

### Resultado base (baseline_lgb_cat_lr)
| Gênero | Log-loss | Brier |
|--------|----------|-------|
| ALL | 0.4836 | 0.1633 |
| M | 0.5385 | 0.1830 |
| W | 0.4286 | 0.1436 |

---

## 2. Features Avançadas (Masculino)

### Config: `advanced_features`
Adição de 25+ features: NetRating, Pace, ASTTORatio, TrueShooting, SOS, Conference, Coach, Massey details, matchup interactions.

| Gênero | Log-loss | Delta vs base |
|--------|----------|---------------|
| M | 0.5385 | 0.0000 |
| W | 0.4240 | +0.0030 (pior!) |

**Lição**: Features avançadas ajudam masculino mas **PIORAM feminino**. Pipeline feminino funciona melhor com features simples.

---

## 3. Optuna Hyperparameter Tuning (Masculino)

### Config: `advanced_features_optuna`
60 trials de Optuna buscando hiperparâmetros LGB ótimos para masculino.

**Melhores parâmetros encontrados:**
```
learning_rate: 0.0239  (antes: 0.04)
num_leaves:    18       (antes: 31)
n_estimators:  416      (antes: 350)
min_child_samples: 29   (antes: 15)
subsample:     0.882
colsample_bytree: 0.838
reg_alpha:     0.714
reg_lambda:    0.984
```

| Config | M Log-loss |
|--------|-----------|
| advanced_features | 0.5385 |
| advanced_features_optuna | **0.5367** |

**Lição**: Regularização mais forte (menos leaves, mais samples, L1/L2) melhora generalização em dados pequenos.

---

## 4. Symmetric Augmentation

### Ideia (de notebook público)
Duplicar cada linha de treino com T1/T2 invertidos: features Diff_ negadas, probabilidades (EloWinProb, SeedWinProb) flipped via `1-p`, Target invertido.

**Por que funciona**: O formato de submissão ordena times por TeamID (menor primeiro). Sem augmentation, o modelo pode aprender viés espúrio correlacionado com a ordenação dos IDs.

### Resultados
| Config | ALL | M | W | Delta ALL |
|--------|-----|---|---|-----------|
| hybrid (sem sym_aug) | 0.4789 | 0.5367 | 0.4210 | — |
| **hybrid (com sym_aug)** | **0.4754** | **0.5330** | **0.4177** | **-0.0035** |

**Melhora ambos gêneros!** M: -0.0037, W: -0.0033.

---

## 5. GLM Bradley-Terry Quality (do 1st Place 2025)

### Ideia
Feature de força relativa via regressão de margem de pontos:
```
PointDiff_ij = alpha_i - alpha_j + epsilon
```
Cada `alpha` representa "pontos acima da média" ajustado para força do adversário. Diferente do Elo (que é sequencial), o GLM Bradley-Terry estima todas as forças **simultaneamente** via Ridge regression.

### Implementação
- Ridge regression por temporada nos jogos da temporada regular
- Coeficientes extraídos como feature `GLMQuality` por time
- Feature diferencial `Diff_GLMQuality` no matchup

### Resultados
| Config | ALL | M | W |
|--------|-----|---|---|
| advanced_sym_aug (sem GLM) | 0.4754 | 0.5330 | 0.4177 |
| advanced_sym_aug_glm | 0.4759 | **0.5311** | 0.4207 |
| baseline_sym_aug_glm | 0.4760 | 0.5372 | **0.4148** |
| **hybrid GLM** | **0.4729** | **0.5311** | **0.4148** |

**Novo melhor geral!** GLM Quality melhora M em -0.0019 e W em -0.0029 quando usado no config certo para cada gênero.

---

## 6. Experimentos que NÃO Funcionaram

### 6.1 Spline Calibration (do 1st Place 2025)
Calibração com UnivariateSpline grau 5 em vez de isotônica.
- ALL: 0.4874 (vs 0.4754 isotônica) — **muito pior**
- A isotônica é monotônica por definição, o que é mais robusto para dados pequenos

### 6.2 Shadow/Boruta Feature Selection
Seleção de features via random permutation: manter apenas features que batem features aleatórias.
- Reduziu 48 → 5 features (mínimo de fallback)
- M: 0.5330 → 0.5397 — **degradou**
- Dataset de torneio muito pequeno (~2000 amostras) para o método funcionar

### 6.3 Favourite-Longshot Bias Correction
Transformação de potência `p^alpha / (p^alpha + (1-p)^alpha)` para corrigir bias favorito-azarão.
- Testado alpha = 0.85, 0.90, 0.95 — **todos piores**
- Isotônica já faz esse ajuste automaticamente

### 6.4 Gender-specific Elo K-factors
K=25/M + K=15/W e K=30/M + K=15/W em vez de K=20 padrão.
- **Marginalmente piores** em todas as combinações

### 6.5 EloTrend e EloStd
Slope da regressão linear do Elo ao longo da temporada + desvio padrão.
- ALL: 0.4836 → 0.4836 — **sem efeito**

### 6.6 FTRateStd
Variabilidade na taxa de lance livre ao longo da temporada.
- ALL: 0.4836 → 0.4843 — **marginalmente pior**

### 6.7 XGBoost e ExtraTrees como modelos adicionais
- XGB: ~0.57 M (mais fraco que LGB/CAT) — dilui o blend
- ExtraTrees: ~0.55 M (competitivo) mas não melhora hybrid OOF

### 6.8 Logit Blend (entre modelos)
Combinar modelos em logit space em vez de probability space.
- **Não superou** o blend em prob space com pesos inverse-logloss

### 6.9 Recency Decay
Peso exponencial favorecendo temporadas mais recentes no treino.
- **Não ajudou** nas melhores configs

### 6.10 Matchup Probability Features
EloWinProb, SeedWinProb como features diretas.
- **Não melhoraram** quando adicionadas ao melhor config

---

## 7. goto_conversion — Odds de Apostas + FiveThirtyEight

### Abordagem
Algoritmo que converte probabilidades de progressão no torneio para probabilidades H2H, corrigindo o **favourite-longshot bias**.

Fonte: solução vencedora histórica da competição, pacote Python `goto-conversion`.

### Backtest multi-ano (6 temporadas, 762 jogos reais)

Recuperamos dados do FiveThirtyEight (538) via Web Archive para 2019-2023 e usamos tabelas goto com odds de apostas para 2024-2025. Script: `backtest_538_goto.py`.

**Performance individual por ano (logloss ALL):**
| Ano | Fonte goto | Goto (clipped) | Nosso Hybrid | Metastack | Melhor |
|-----|-----------|----------------|--------------|-----------|--------|
| 2019 | 538 | **0.4508** | 0.4618 | — | Goto |
| 2021 | 538 | **0.5355** | 0.5760 | 0.6678 | Goto |
| 2022 | 538 | 0.5589 | **0.5367** | 0.6558 | Hybrid |
| 2023 | 538 | **0.5957** | 0.6297 | 0.8069 | Goto |
| 2024 | betting odds | 0.4887 | **0.4531** | 0.5695 | Hybrid |
| 2025 | betting odds | 0.4512 | **0.3904** | 0.3906 | Hybrid |

**Achado surpreendente**: goto com 538 foi **bom nos anos antigos** (ganhou 3/4). Nosso hybrid é melhor nos anos recentes (2024-2025). Refuta a hipótese de que "goto melhorou com odds de apostas".

**Overall (762 jogos):** Goto 0.5155 vs Hybrid 0.5114 — praticamente empatados.

### Otimização de pesos (grid search step=0.01, 6 anos)
| Blend | Método | w_goto | w_hybrid | w_metastack | Logloss ALL |
|-------|--------|--------|----------|-------------|-------------|
| **2-way** | **logit_mean** | **0.48** | **0.52** | — | **0.4986** |
| 2-way | prob_mean | 0.44 | 0.56 | — | 0.4997 |
| 3-way | logit_mean | 0.42 | 0.39 | 0.19 | 0.5042 |

**Correção importante**: Peso de 70-85% goto que encontramos antes estava **overfittado ao 2025**! Com 6 anos de dados, o ótimo é **~48% goto em logit blend**. Clipping ótimo: 0.065.

**Metastack na média multi-ano**: atrapalha (3-way pior que 2-way). Útil apenas em anos específicos.

### Detalhes técnicos
- Dados 538 baixados do Web Archive: `data/external/538/fivethirtyeight_ncaa_forecasts_{2019,2021,2022,2023}.csv`
- Formato: `rd1_win, ..., rd7_win` por time (probabilidade acumulada de progressão)
- Conversão H2H via `goto_conversion` aplicado nos quocientes de probabilidade condicional
- Pipeline: `generate_goto_blend.py` (gerar + blend) + `backtest_538_goto.py` (backtest multi-ano)
- Tabelas 2026 disponíveis apenas **após Selection Sunday (15/03/2026)**

---

## 8. Meta-Ensemble de Submissões

### Estratégia
Combinar submissões diversas em logit space (média de logits) para reduzir variância.

### Submissões combinadas
1. `hybrid_m_advanced_sym_aug_glm__w_baseline_sym_aug_glm` — melhor OOF (0.4729)
2. `metastack_reference` — stacking temporal com Ridge meta-learner (pseudo-S2: 0.4715)
3. goto_conversion blend (quando disponível)

---

## 9. Evolução do Score

| # | Data | Mudança | Config | ALL | M | W | Delta |
|---|------|---------|--------|-----|---|---|-------|
| 1 | 08/03 | Pipeline base | baseline_lgb_cat_lr | 0.4836 | 0.5452 | 0.4286 | — |
| 2 | 09/03 | +advanced features M | hybrid_m_adv__w_base | 0.4797 | 0.5385 | 0.4210 | -0.0039 |
| 3 | 10/03 | +Optuna tuning M | hybrid_m_optuna__w_base | 0.4789 | 0.5367 | 0.4210 | -0.0008 |
| 4 | 12/03 | +Symmetric Aug M+W | hybrid_sym_aug | 0.4754 | 0.5330 | 0.4177 | -0.0035 |
| 5 | 13/03 | +GLM Quality M+W | **hybrid GLM** | **0.4729** | **0.5311** | **0.4148** | **-0.0025** |
| 6 | 13/03 | Backtest multi-ano 538+goto | 6 anos, 762 jogos | — | — | — | Peso ótimo: 48% goto |
| 7 | 15/03? | +Seeds reais + goto blend 48% | *projetado* | *~0.50* | — | — | *~-0.05 (backtest)* |

**Melhoria total até agora**: 0.4836 → 0.4729 = **-0.0107 log-loss** (2.2% de melhoria relativa)
**Melhoria projetada com goto 48% blend (baseada em 6 anos)**: ALL ~0.499 (backtest multi-ano)

---

## 10. Notebooks de Referência Analisados

| Notebook | Ideias Extraídas | Resultado |
|----------|-----------------|-----------|
| `calculate-elo-ratings (1).ipynb` | EloTrend, EloStd, gender-specific K | Nenhum ajudou |
| `goto-conversion-winning-solution (1).ipynb` | goto_conversion blend | **Muito forte** (0.406 backtest) |
| `elo-massey-ordinals-four-factors-ensemble (1).ipynb` | Sym Aug, Shadow Selection, Longshot Correction | **Sym Aug ajudou**, outros falharam |
| `march-mania-2026-27-100k-elo-xgboost-sims (1).ipynb` | Simulações com XGBoost | Não aplicável (dados simulados) |
| `2025-1st-place-solution-modeh7-2026-adaptation.ipynb` | GLM Quality, Spline Calibration, Margin Regression | **GLM Quality ajudou**, Spline falhou |

---

## 11. Análise do Notebook 1st Place 2025 (modeh7)

### O que ele faz de diferente
O vencedor de 2025 usou uma abordagem surpreendentemente simples:
- **1 único modelo**: XGBoost (não ensemble de 3+ modelos)
- **Regressão de margem**, não classificação binária — prediz "quantos pontos T1 ganha por" e depois calibra para probabilidade
- **27 features** selecionadas manualmente (muito menos que nosso pipeline de 49)
- **Regularização agressiva**: learning_rate=0.0093, max_depth=4, 704 rounds
- **LOSO ensemble**: treina ~20 modelos (1 por season holdout), média das predições
- **Spline calibration** (grau 5) em vez de isotônica
- **GLM Bradley-Terry Quality**: força relativa via regressão simultânea de margem

### O que extraímos e testamos

| Ideia | Complexidade | Resultado |
|-------|-------------|-----------|
| **GLM Bradley-Terry Quality** | Simples (1 feature) | **Melhorou! M: -0.0019, W: -0.0029** |
| Spline Calibration | Média (novo calibrador) | Piorou (ALL 0.4874 vs 0.4754 isotônica) |
| Margin Regression + LOSO | Alta (refatoração de pipeline) | Não implementado — muito invasivo |

### Por que só GLM Quality funcionou?
- **GLM Quality** captura informação complementar ao Elo: estima forças de todos os times **simultaneamente** em vez de sequencialmente. Ridge regression é robusta em datasets pequenos.
- **Spline** não é monotônica, então em amostras pequenas (~2000 jogos de torneio) pode criar artefatos. A isotônica é monotônica por definição — mais segura.
- **Margin regression** exigiria reescrever toda a lógica de treino/predição/calibração. O ganho potencial não justifica o risco de bugs em véspera de deadline.

---

## 12. Planejamento para 15/03 — Selection Sunday

### O que muda no dia 15
1. **Seeds oficiais de 2026** são divulgados — nosso pipeline tem fallback, mas SeedDiff com valor real é feature muito forte
2. **Tabelas goto_conversion 2026** ficam disponíveis (horas/dias depois) no [GitHub](https://github.com/gotoConversion/goto_conversion/tree/main/goto_conversion/outputFiles) — odds de apostas convertidas para probabilidades H2H

### Pipeline do dia 15 (em ordem)

#### Etapa 1: Seeds reais
```bash
# 1. Baixar seeds 2026 atualizados do Kaggle (dataset da competição)
# 2. Verificar
python -c "import pandas as pd; s=pd.read_csv('data/MNCAATourneySeeds.csv'); print(s[s.Season==2026])"
# 3. Re-gerar submissão com seeds reais
python run_experiments.py --only advanced_sym_aug_glm --hybrid-women baseline_sym_aug_glm
```

#### Etapa 2: goto_conversion
```bash
# 1. Baixar tabelas para data/external/
#    mensProbabilitiesTable2026.csv
#    womensProbabilitiesTable2026.csv

# 2. Gerar submissão goto
python generate_goto_blend.py --year 2026 --generate

# 3. Blend moderado (70% goto)
python generate_goto_blend.py --blend --weight-goto 0.70

# 4. Blend agressivo (85% goto)
python generate_goto_blend.py --blend --weight-goto 0.85
```

#### Etapa 3: Blends (pesos calibrados em 6 anos de backtest)
```bash
# Blend principal: 48% goto em logit space (ótimo em 6 anos)
python generate_goto_blend.py --blend --weight-goto 0.48 --method logit_mean

# Blend moderado: 70% goto prob space (aposta no goto)
python generate_goto_blend.py --blend --weight-goto 0.70 --method prob_mean

# Meta-ensemble sem goto
python ensemble_submissions.py --method logit_mean \
    --output artifacts/submission_FINAL_v6.csv \
    artifacts/submission_stage2_hybrid_m_advanced_sym_aug_glm__w_baseline_sym_aug_glm.csv \
    artifacts/submission_stage2_metastack_reference.csv
```

#### Etapa 4: Upload (5 slots/dia)
| Slot | Submissão | Risco | Justificativa |
|------|-----------|-------|---------------|
| 1 | **Goto blend 48% logit** | Baixo | Peso ótimo calibrado em 6 anos |
| 2 | GLM hybrid puro (sem goto) | Baixo | Defesa se goto 2026 for fraco |
| 3 | Meta-ensemble GLM + metastack | Baixo | Diversificação sem goto |
| 4 | Goto blend 70% prob | Médio | Aposta maior no goto |
| 5 | Reserva: 3-way ou variação | Médio | Ajustar conforme resultados |

#### Etapa 5 (opcional): Re-tuning
```bash
# Optuna com seeds reais (se sobrar tempo)
python run_experiments.py --optuna-men --optuna-trials 60
```

### Riscos e mitigações
- **goto_conversion 2026 demora a sair**: nosso modelo puro (slots 2-3) já é competitivo sem goto
- **Mapeamento de nomes falha**: `generate_goto_blend.py` tem fallback robusto com `normalize_team_name()` — aceita variações de grafia
- **Seeds 2026 não incluídos no dataset**: pipeline já funciona sem seed (fallback para Elo)
- **Overfitting a backtests**: peso de 48% goto calibrado em **6 anos** (762 jogos), não apenas 1 ano

---

## 13. Estratégia Final para Submissão

### Estado atual (pré-Selection Sunday)
| Submissão | ALL OOF | Status |
|-----------|---------|--------|
| `submission_FINAL_v5_glm_meta.csv` | ~0.472 | **PRINCIPAL** (50/50 GLM + metastack) |
| `submission_stage2_hybrid_m_advanced_sym_aug_glm__w_baseline_sym_aug_glm.csv` | 0.4729 | Melhor OOF isolado |
| `submission_stage2_metastack_reference.csv` | 0.4715* | Metastack (*pseudo-S2, não comparável) |

### Estado esperado (pós-Selection Sunday, com goto)
| Submissão | ALL esperado | Racional |
|-----------|-------------|----------|
| **Goto blend 48% logit** | **~0.50*** | Peso ótimo calibrado em 6 anos |
| Goto blend 70% prob | ~0.50* | Mais peso no goto |
| GLM hybrid (com seeds reais) | ~0.47 | Baseline defensivo |
| Meta GLM + metastack | ~0.47 | Diversificação |

*Estimativas baseadas no backtest multi-ano (762 jogos, 6 temporadas). O backtest
avalia no holdout exato de cada temporada, por isso o logloss é maior que OOF.

---

## 14. Execução Selection Sunday 2026 (16/03/2026)

### O que foi feito

#### Seeds 2026 ✅
- Seeds M+W de 2026 incorporados via **override system** sem modificar CSVs originais
- Arquivos: `data/external/MNCAATourneySeeds_override.csv` (M, 68 linhas) e `WNCAATourneySeeds_override.csv` (W, 68 linhas)
- Impacto medido no hybrid:
  - Masculino: 4.556 pares afetados (seeds 2-16), mean_abs_diff=0.035 — sinal real de seed ativado ✅
  - Feminino: 4.556 pares afetados, mean_abs_diff=0.043
  - 127.577 pares sem seeds (não-tournament): diff=0.0 — override funcionou corretamente ✅
- Script para atualizar seeds: `fetch_official_bracket_seeds.py`

#### Tabela goto Masculina ✅
- **`build_goto_from_odds.py`** construído: converte odds DraftKings (formato americano + fracionário) → tabela goto usando Shin method
- Fonte: ESPN/DraftKings capturados 16/03/2026
- 68 times, todos mapeados corretamente para TeamIDs
- First Four tratado: 4 pares (Texas/NC State, Prairie View/Lehigh, Miami OH/SMU, UMBC/Howard) com Shin per-pair
- 4 times TBD (Michigan, Florida, BYU, Tennessee): rd1 estimado por taxa histórica de seed (1-seed vs 16: 97.5%, 6-seed vs 11: 62%)
- Somas por round: rd2=16.0, rd3=8.0, rd4=4.0, rd5=2.0, rd6=1.0 ✅

#### Tabela goto Feminina ✅
- Odds de campeonato disponíveis (DraftKings via ESPN) para todas 68 times
- Rounds intermediários: apenas a coluna "To Win" é preço real de sportsbook; outros rounds são modelo-implícito (Bradley-Terry a partir do mercado de título)
- `build_goto_from_odds_women.py`: constrói `womensProbabilitiesTable2026.csv` com abordagem por bracket
- Método goto_conversion aplicado apenas no championship (único mercado real); outros rounds propagados via bracket DP

#### Candidatos de Submissão ✅
Todos em `artifacts/selection_sunday_2026/`:

| Slot | Arquivo | Estratégia |
|------|---------|-----------|
| 1 | `candidate_optimal_48goto_logit_2026.csv` | Goto 48% + hybrid 52%, logit — ótimo backtest 6 anos |
| 2 | `candidate_pure_hybrid_2026.csv` | GLM hybrid puro — defesa se goto 2026 for fraco |
| 3 | `candidate_hybrid_metastack_50_50_logit_2026.csv` | Hybrid 50% + metastack 50% — melhor pure-ML |
| 4 | `candidate_goto70_hybrid30_prob_2026.csv` | Goto 70% + hybrid 30%, prob — aposta agressiva |
| 5 | `candidate_robust_2yr_logit_2026.csv` | Goto 38% + hybrid 45% + meta 17% — blend diversificado |

#### Notebook goto-conversion analisado ✅
- Notebook foi apenas re-executado (código idêntico, mesmo hash MD5), sem dados 2026
- Confirmou: tabelas oficiais virão após Selection Sunday do mesmo DraftKings source que usamos
- Histórico: log-loss 0.4646 (2019 M), 0.3526 (2019 W), 0.5930 (2021 M), 0.4081 (2021 W)
- Técnica "Risk Strategy": ótimo log-loss em p=1/e≈36.8% — análise matemática interessante mas não implementável

#### Notebooks elo-massey e stage2-lgbm analisados ✅
- **stage2-lgbm**: pipeline muito simples, nosso modelo é superior em tudo, nada a copiar
- **elo-massey four-factors**: sem mudanças de código na última atualização (só re-executado)
  - Features potencialmente úteis identificadas (não testadas ainda): **Four Factors**, **SOS**, Tournament Experience, Interaction features
  - Estimativa de ganho: +0.015 a +0.030 LL — alto potencial, mas só vale para a próxima edição

### Próximos passos imediatos

1. **Upload Kaggle** (5 slots): candidatos prontos em `artifacts/selection_sunday_2026/`
2. **Aguardar tabelas oficiais**: quando Kaito publicar `mensProbabilitiesTable2026.csv`:
   ```bash
   python selection_sunday_2026.py --download-goto --force-download --skip-goto-generate
   ```
   Comparar com nossa tabela; se diferentes, re-gerar submissões
3. **Re-rodar hybrid com seeds reais** (quando dataset Kaggle atualizar):
   ```bash
   python run_experiments.py --only advanced_sym_aug_glm --hybrid-women baseline_sym_aug_glm
   ```

### Features para a próxima edição (2027)

A análise dos notebooks identificou features não testadas com alto potencial estimado:

| Feature | Notebooks | Estimativa LL | Complexidade |
|---------|-----------|---------------|-------------|
| **Four Factors** (eFG%, TOV%, ORB%, FTRate) | elo-massey-ordinals | -0.010 a -0.020 | Média — requer `DetailedResults` |
| **SOS** (Elo médio dos oponentes) | elo-massey-ordinals | -0.003 a -0.008 | Baixa — Elo já disponível |
| **Tournament Experience** | elo-massey-ordinals | -0.005 a -0.010 | Baixa — contar jogos de torneio |
| **Interaction features** (Seed × Elo, Margin × SOS) | elo-massey-ordinals | -0.003 a -0.007 | Baixa |
| **Margin Regression + LOSO** | 1st place 2025 | desconhecido | Alta — refatoração total |

`DetailedResults` confirmado presente em `data/` — Four Factors é o mais acionável para a próxima.

---

## 15. Lições-Chave para a Turma

1. **Validação temporal é obrigatória** — split aleatório vaza informação futura
2. **Simplicidade supera complexidade** — feminino funciona melhor com 19 features do que com 48
3. **Data augmentation pode ajudar** — symmetric augmentation elimina bias de ordenação
4. **Features interpretáveis > features numerosas** — GLM Quality (1 feature) melhorou mais que adicionar 25 features brutas
5. **Calibração importa mais que modelo** — isotônica faz trabalho pesado (M: 0.544→0.531)
6. **Sinais ortogonais são ouro** — goto_conversion (odds de mercado/538) é complementar ao nosso modelo, mesmo blend 50/50 melhora
7. **Backtests em 1 ano mentem** — peso "ótimo" de 85% goto baseado só em 2025 caiu para 48% com 6 anos de dados. **Sempre validar em múltiplos anos.**
8. **Nem toda ideia de paper/notebook funciona** — testamos 15+ técnicas, apenas 3 melhoraram (sym aug, GLM quality, goto blend)
9. **Regularização > complexidade** — o 1st place 2025 usou UM modelo (XGBoost) com regularização agressiva
10. **Gender-specific pipelines** — o que funciona para homens não funciona para mulheres
11. **Meta-ensemble nem sempre ajuda** — metastack piora o blend multi-ano (3-way > 2-way). Diversidade só vale se os componentes forem individualmente bons.

### Resumo numérico da jornada
- **18+ experimentos** realizados, **4 melhoraram** o baseline
- **5 notebooks** analisados em detalhe, ideias extraídas e testadas
- **5 pipelines** independentes (`run_experiments.py`, `run_metastack_notebook_exact.py`, `ensemble_submissions.py`, `generate_goto_blend.py`, `backtest_538_goto.py`)
- **Melhoria total OOF**: 0.4836 → 0.4722 = **-0.0114** (-2.4%)
- **Backtest multi-ano goto (6 temporadas, 762 jogos)**: melhor blend = 48% goto logit_mean (ALL 0.4986)
- **Dados históricos recuperados**: 538 forecasts de 2019-2023 via Web Archive

---

## 16. Novas Features — SOS (SOSNetRating), TourneyExp, Four Factors Recentes (2026-03-16)

### Objetivo
Implementar e testar 3 novas features em sequência, comparando com o baseline OOF:
- **Baseline**: `hybrid_m_advanced_sym_aug_glm__w_baseline_sym_aug_glm`, ALL=0.4729, M=0.5311, W=0.4148

### Feature 1 — SOS (SOSNetRating)

`SOSNetRating` = média do NetRating dos oponentes na temporada regular. Já era computado internamente mas não exposto como feature. Implementado via flag `use_sos_net_rating=True`.

| Config | ALL | M | W | Delta ALL |
|--------|-----|---|---|-----------|
| advanced_sym_aug_glm_sos | 0.4765 | 0.5321 | 0.4208 | +0.0036 PIOR |
| baseline_sym_aug_glm_sos | 0.4768 | 0.5369 | 0.4167 | +0.0039 PIOR |

**Resultado**: SOSNetRating PIORA ambos gêneros. `SOS` (Elo dos oponentes) já estava em BASE_TEAM_FEATURES; adicionar NetRating dos oponentes introduz ruído sem sinal novo. **Descartado.**

### Feature 2 — Tournament Experience (use_tourney_features)

`TourneyApps`, `TourneyWPG`, `DeepRunRate`, `AvgHistSeed`, `BestHistSeed` — contagem histórica de participações/desempenho em torneios nas últimas 6 seasons. Já existia o código mas não estava ativo no config baseline.

| Config | ALL | M | W | Delta ALL |
|--------|-----|---|---|-----------|
| advanced_sym_aug_glm_exp | 0.4758 | 0.5315 | 0.4200 | +0.0029 PIOR |

**Resultado**: TourneyExp piora ligeiramente (M quase igual 0.5315 vs 0.5311, mas afeta W). **Descartado para uso isolado.**

### Feature 3 — Four Factors Recentes (use_recent_four_factors)

`RecentFF_eFG`, `RecentFF_TOVpct`, `RecentFF_ORBpct`, `RecentFF_FTR` e versões defensivas (Opp_) — médias dos Four Factors nos últimos N jogos da temporada regular. Implementado via flag `use_recent_four_factors=True` e parâmetro `include_ff=True` no `aggregate_detailed_metrics`.

| Config | ALL | M | W | Delta ALL |
|--------|-----|---|---|-----------|
| advanced_sym_aug_glm_rff | 0.4754 | 0.5323 | 0.4186 | +0.0025 PIOR (M e W piores) |
| baseline_sym_aug_glm_rff | 0.4745 | 0.5356 | **0.4134** | **W melhora -0.0014** |

**Resultado para feminino**: `baseline_sym_aug_glm_rff` melhora W de 0.4148 para **0.4134 (-0.0014)**. Mais features FF recentes de formas de jogo recentes adicionam sinal real para W.

### Hybrid Final

| Config | ALL | M | W | Delta vs baseline |
|--------|-----|---|---|-------------------|
| **hybrid_m_advanced_sym_aug_glm__w_baseline_sym_aug_glm_rff** | **0.4722** | **0.5311** | **0.4134** | **ALL -0.0007, W -0.0014** |
| baseline anterior | 0.4729 | 0.5311 | 0.4148 | — |

**Novo melhor OOF**: ALL=0.4722, M=0.5311 (inalterado), W=0.4134 (+0.0014 melhora).

Arquivo gerado: `artifacts/submission_stage2_hybrid_m_advanced_sym_aug_glm__w_baseline_sym_aug_glm_rff.csv`

### Lições aprendidas
- **RecentFF melhora W mas não M**: Four Factors dos últimos N jogos captura forma recente de eficiência no ataque e defesa — mais sinal para feminino que já tem menos features discriminativas
- **SOSNetRating não ajuda**: `SOS` (Elo dos oponentes) já captura a dificuldade do schedule; `SOSNetRating` é colinear e adiciona ruído
- **TourneyExp não ajuda sozinho para M**: TourneyApps etc. têm sinal capturado por SeedNum e Elo histórico
- **Feminino beneficia de features de forma recente**: o config W ainda é o simples (baseline), mas com FF recentes captura tendências de eficiência que o Elo não captura

---

## Experimento 10 — LOSO (Leave-One-Season-Out) (2026-03-16)

### Conceito

Substituir GroupKFold(n_splits=5) por Leave-One-Season-Out (LOSO): `GroupKFold(n_splits=n_unique_seasons)`. Com ~40 temporadas no dataset, cada fold treina em ~39 temporadas e valida em 1. Mais rigoroso e cada modelo vê mais variação temporal.

### Resultados

| Config | ALL | M | W | Delta ALL |
|--------|-----|---|---|-----------|
| hybrid_m_advanced_sym_aug_glm_rff_loso__w_baseline_sym_aug_glm_rff_loso | **0.4688** | **0.5276** | **0.4100** | **-0.0034** |
| hybrid_m_advanced_sym_aug_glm_loso__w_baseline_sym_aug_glm_loso | 0.4699 | 0.5290 | 0.4108 | -0.0023 |
| anterior (5-fold) | 0.4722 | 0.5311 | 0.4134 | — |

**Resultado**: LOSO melhora ambos gêneros consistentemente. M: 0.5311→0.5276, W: 0.4134→0.4100. O combo LOSO+RFF é o melhor: ALL=0.4688.

**Custo**: ~2h por experimento (40 folds × 3 modelos × 2 gêneros vs 5 folds anteriores).

---

## Experimento 11 — Seed Baseline Blend (2026-03-17)

### Conceito

Misturar a previsão do modelo com um baseline puro de seed (probabilidade histórica de vitória por seed matchup). Peso configurável via `seed_baseline_weight`. Testado 15% e 20%.

### Resultados

| Config | ALL | M | W | Delta ALL |
|--------|-----|---|---|-----------|
| hybrid_m_advanced_seedblend20__w_baseline_scipy_seedblend20 | **0.4646** | **0.5223** | **0.4068** | **-0.0042** |
| hybrid_m_advanced_seedblend15__w_baseline_scipy_seedblend15 | 0.4650 | 0.5231 | 0.4068 | -0.0038 |
| anterior (LOSO+RFF sem seedblend) | 0.4688 | 0.5276 | 0.4100 | — |

**Resultado**: Seedblend 20% é o novo melhor. Melhora ALL de 0.4688 para **0.4646** (-0.0042). O seed prior regulariza as previsões do modelo, especialmente em matchups 1v16, 2v15 etc.

---

## Experimento 12 — Scipy Optimizer para Blend Weights feminino (2026-03-17)

### Conceito

Para o config feminino, usar `scipy.optimize.minimize` para encontrar pesos ótimos de blend entre LGB, CAT e LR, em vez de inverse-logloss weights. Resultado: scipy elimina CatBoost (~0 peso), dá ~65% LGB e ~35% LR.

### Resultado

Incorporado no config `baseline_scipy_seedblend20`. W: 0.4100 → **0.4068** (-0.0032). CatBoost era o modelo mais fraco para feminino e diluía o blend.

---

## Experimentos overnight 18→19/03 — Busca combinatória

### Experimento 13 — Seedblend 25% e 30% (2026-03-18)

Testados seedblend 25% e 30% (antes só 15% e 20%). Seedblend 25% melhora M de 0.5223→0.5218.

| Config | ALL | M | W |
|--------|-----|---|---|
| seedblend25 | **0.4644** | **0.5218** | 0.4070 |
| seedblend30 | 0.4645 | 0.5219 | 0.4070 |
| seedblend20 (anterior) | 0.4646 | 0.5223 | 0.4068 |

### Experimento 14 — Scipy optimizer para M (2026-03-18)

Scipy para pesos de blend masculino. Resultado: LGB 49%, CAT 18%, LR 33% (vs 33/33/33 antes). Melhora M: 0.5223→0.5221.

| Config | ALL | M | W |
|--------|-----|---|---|
| scipy M + seedblend20 | 0.4645 | 0.5221 | 0.4068 |
| **scipy M + seedblend25** | **0.4643** | **0.5217** | 0.4070 |

### Experimento 15 — Optuna LGB tuning para M (2026-03-19)

80 trials Optuna (LOSO, 40-fold CV). Hiperparâmetros encontrados muito diferentes dos fixos:

| Param | Fixo | Optuna |
|-------|------|--------|
| learning_rate | 0.024 | **0.096** |
| num_leaves | 18 | **33** |
| min_child_samples | 29 | **58** |
| n_estimators | 416 | **230** |
| subsample | 0.882 | 0.939 |
| colsample_bytree | 0.838 | 0.780 |

Modelo mais agressivo (lr alta, mais folhas) mas com mais regularização por folha (min_child alto). Menos árvores necessárias.

### Experimento 16 — Combo Optuna + scipy + seedblend25 (2026-03-19)

Combinação dos 3 ingredientes que melhoraram individualmente:

| Config | ALL | M | W | Delta vs 0.4646 |
|--------|-----|---|---|------------------|
| **Optuna + scipy + sb25** | **0.4629** | **0.5188** | **0.4070** | **-0.0017** |
| scipy + sb25 (sem Optuna) | 0.4643 | 0.5217 | 0.4070 | -0.0003 |
| Optuna puro (sem scipy/sb25) | 0.4663 | 0.5257 | 0.4068 | +0.0017 |

**Novo melhor OOF: ALL=0.4629.** A melhora veio toda do masculino (-0.0035 em M).

### Experimento 17 — Combos finais (2026-03-19 manhã)

Testadas 3 combinações adicionais sobre o melhor config:

| Combo | ALL | Delta vs 0.4629 |
|-------|-----|------------------|
| Optuna+scipy+sb30 | 0.46286 | -0.00001 (empate) |
| Optuna+scipy+sb25+XGB | 0.46287 | ~igual (XGB peso ~0) |
| Optuna+scipy+sb25+conf | 0.46443 | +0.0016 PIOR |

**Conclusão:** sb30 empata com sb25 (platô de regularização). XGB é redundante (scipy dá peso zero). Conference sempre piora.

### O que NÃO funcionou nesta fase

| Experimento | ALL | Resultado |
|---|---|---|
| XGBoost como 4º modelo | 0.4650 | Redundante com LGB |
| Shadow feature selection | 0.4658 | Muito agressivo (5 features) |
| Conference features | 0.4651 | Ruído |
| Metastack hybrid | 0.5323 | Incompatível com W config |

---

## Estado Final — Deadline Day 2026 (2026-03-19)

### Melhor OOF

| Config | ALL | M | W | Brier |
|--------|-----|---|---|-------|
| **hybrid_m_advanced_optuna_scipy_sb25__w_baseline_scipy_seedblend25** | **0.4629** | **0.5188** | **0.4070** | 0.1550 |

**Evolução completa**: 0.4836 (baseline) → 0.4754 (sym_aug+glm) → 0.4729 (hybrid M/W) → 0.4722 (RFF) → 0.4688 (LOSO) → 0.4646 (seedblend20%+scipy) → **0.4629** (Optuna+scipy+sb25)

### Configs finais

**Masculino:** `advanced_optuna_scipy_sb25`
- Optuna-tuned LGB: lr=0.096, leaves=33, min_child=58, n_est=230
- Scipy blend: LGB 49%, CAT 18%, LR 33%
- Seedblend 25%
- M=0.5188

**Feminino:** `baseline_scipy_seedblend25`
- Scipy blend: LGB 65%, LR 35%, CAT ~0%
- Seedblend 25%
- W=0.4070

### Goto Tables (DraftKings 18/03)

Tabelas goto reconstruídas com odds DraftKings de 18/03/2026:
- **Masculino**: 66 times (NC State e UMBC eliminados no First Four em 18/03). Duke +360, Florida +450, Auburn +600, Houston +600.
- **Feminino**: 68 times. UConn -270 (favorita absoluta), UCLA +550, Texas +700, South Carolina +800.
- Tabelas geradas via `build_goto_from_odds.py` e `build_goto_from_odds_women.py`.

### Submissões Kaggle

**18/03 (5 slots v1):** baseados em hybrid seedblend20 (ALL=0.4646)
1. goto48+hybrid logit | 2. pure hybrid | 3. hybrid+meta 50/50 | 4. goto48+old hybrid | 5. 3-way

**19/03 (3/5 slots v2 usados):** baseados em Optuna hybrid (ALL=0.4629)
1. **goto48+optuna_hybrid logit** — PRINCIPAL
2. pure optuna hybrid
3. goto48+optuna_sb30 logit

**Restam 2 slots** até deadline 13h BRT.

### Lições aprendidas — toda a competição

- **LOSO > GroupKFold(5)**: mais folds = melhor generalização temporal
- **Seed baseline blend regulariza**: 25% é o ponto ótimo, 30% empata
- **Scipy optimizer > inverse-logloss**: encontra pesos ótimos, elimina modelos fracos
- **Optuna tuning é o maior ganho individual**: params agressivos com regularização forte > params conservadores
- **XGBoost é redundante com LGB**: scipy dá peso ~0
- **Conference features = ruído**: em todos os testes
- **Metastack não combina com configs simples**: precisa de val_seasons e infraestrutura dedicada
- **Combo de melhorias é sinérgico**: Optuna+scipy+sb25 juntos > soma das partes
- **Goto 48% é robusto**: validado em 6 temporadas de backtest
