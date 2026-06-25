# Plano de melhoria — NCAA Kaggle 2026

Atualizado em `2026-03-10`.

## Regra de ouro

**Apenas configs que superam o melhor resultado atual entram no default.**

- O `experiment_suite()` em `run_experiments.py` deve conter apenas configs validados.
- Qualquer config experimental deve ser testado via `--only nome_do_config`.
- Se o resultado OOF ALL blend_calibrated for **menor** que o melhor atual, o config substitui o anterior no default.
- Se for **igual ou pior**, o config NAO entra no default. Pode ficar documentado aqui como tentativa.
- O mesmo vale para hybrids: so entra no loop de main() se bater o `HYBRID_EXPERIMENT_NAME` atual.

### Melhor resultado atual (referencia)

| Metrica | Valor | Config |
|---------|-------|--------|
| OOF ALL LogLoss | **0.4785** | `hybrid_m_advanced__w_baseline_tuned_fast8` |
| OOF M LogLoss | **0.5347** | `advanced_features` |
| OOF W LogLoss | **0.4223** | `baseline_tuned_fast8` |
| Pseudo-S2 Brier | **0.1713** | metastack `extra_trees_stack` |

Qualquer alteracao no default deve atualizar esta tabela.

---

## Melhorias priorizadas

### P0 — Seeds oficiais (15/03)

**Impacto esperado: alto (~0.010-0.015 LogLoss)**

- Selection Sunday: 15 de marco de 2026.
- Quando sair, re-rodar TODO o pipeline com seeds reais.
- SeedDiff e uma das features mais fortes e esta como NaN para 2026 agora.
- Feminino tambem ganha seeds.
- Acao: `python run_experiments.py` + `python run_metastack_notebook_exact.py --max-cell 8` + `python ensemble_submissions.py`

### P1 — Feminino avancado

**Impacto esperado: medio (W hoje usa baseline simples com 18 features)**

O feminino usa `baseline_tuned_fast8` com 18 features. O masculino usa `advanced_features` com 48 features. Tem margem para melhorar W com:

- `use_advanced_features=True`
- `use_matchup_interactions=True`
- Features de Four Factors ja disponiveis

Testar:
```bash
python run_experiments.py --only advanced_features
# Comparar W logloss com 0.4223
```

Se W melhorar, criar novo hybrid com M=advanced_features + W=advanced_features.

### P2 — Optuna para tuning fino

**Impacto esperado: medio (0.005-0.010 LogLoss)**

Hiperparametros atuais sao fixos e razoaveis, mas nao otimizados:
- LGB: lr=0.04, leaves=31, estimators=350
- CAT: lr=0.04, depth=6, estimators=350

Usar Optuna com temporal CV (GroupKFold) para buscar:
- `learning_rate`: [0.01, 0.08]
- `num_leaves`: [8, 63]
- `n_estimators`: [200, 800]
- `min_child_samples`: [5, 30]
- `subsample`: [0.7, 0.95]
- `reg_alpha`, `reg_lambda`

**Importante:** otimizar por genero separadamente.

### P3 — Modelos por bucket de seed

**Impacto esperado: baixo-medio (especifico para matchups extremos)**

Dinamica de 1v16 e muito diferente de 4v5 ou 8v9. Ideias:
- Feature de `SeedGap` bucket (close, medium, blowout expected)
- Modelo auxiliar leve para ajustar probabilidades por faixa de seed
- Calibracao separada por bucket

Risco: overfitting com pouca amostra por bucket.

### P4 — Dados externos publicos

**Impacto esperado: variavel**

Fontes potenciais:
- Rankings publicos adicionais (KenPom, BPI, NET se disponiveis)
- Historico detalhado de jogadores
- Injury reports publicos

Regras da competicao: dados externos permitidos se publicos e acessiveis a todos.

### P5 — Ensemble mais diverso no metastack

**Impacto esperado: baixo**

O metastack ja usa 5-6 modelos. Possibilidades:
- Adicionar XGB ao metastack (ja tem suporte condicional)
- Neural network simples como membro do stack
- Variar janelas de features entre modelos

---

## Tentativas que NAO funcionaram (nao repetir)

| Tentativa | Resultado | Por que nao funcionou |
|-----------|-----------|----------------------|
| XGBoost no ensemble regular | ALL=0.4846 (pior) | Modelo mais fraco (~0.57 M), dilui blend |
| ExtraTrees no ensemble regular | ALL=0.4796 (pior) | Nao supera LGB+CAT+LR com calibracao |
| Logit-space blending | ALL=0.4812 (pior) | Calibracao isotonica funciona melhor com prob-space |
| Recency decay (0.92/0.93) | ALL=0.4817 (pior) | Pesos temporais prejudicaram o CV |
| Matchup probability features | ALL=0.4816 (pior) | Features redundantes com Elo/Seed existentes |
| n_estimators 350→500 | Piorou | Overfitting com mesma learning rate |
| 5 modelos no blend | ALL=0.4846 | Mais modelos ≠ melhor quando os extras sao fracos |

---

## Submissoes prontas para o Kaggle

| Prioridade | Arquivo | Estrategia |
|------------|---------|-----------|
| 1 | `submission_FINAL_meta_ensemble.csv` | 50/50 logit: pipeline best + metastack ET |
| 2 | `submission_FINAL_meta_ensemble_3way.csv` | 40/40/20: pipeline + metastack + hybrid_et |
| 3 | `submission_stage2_hybrid_m_advanced__w_baseline_tuned_fast8.csv` | Single best pipeline |

Apos seeds oficiais, re-gerar todas e re-fazer meta-ensemble.

---

## Checklist pre-submissao

- [ ] Seeds 2026 oficiais inseridos em `data/`
- [ ] Re-rodar `run_experiments.py` (gera pipeline best)
- [ ] Re-rodar `run_metastack_notebook_exact.py --max-cell 8` (gera metastack)
- [ ] Re-gerar meta-ensemble via `ensemble_submissions.py`
- [ ] Verificar pred stats (mean ~0.5, range [0.025, 0.975])
- [ ] Submeter no Kaggle (limite: 5 submissions/dia)
