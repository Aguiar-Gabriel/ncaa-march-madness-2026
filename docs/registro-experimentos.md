# Registro de experimentos

Atualizado em `2026-03-10`.

## Defaults atuais

- `run_experiments.py`: melhor config local segue `hybrid_m_advanced__w_baseline_tuned_fast8`.
- `run_metastack_notebook_exact.py`: o default agora eh `extra_trees_stack`.
- poda por `SHAP` foi removida do fluxo principal porque piorou os resultados.

## Benchmark do notebook `metastack`

Referencias:

- notebook salvo: `Pseudo-S2 Brier = 0.17340712`, `OOF Model Skill = 0.14718520`
- reproducao local exata sem EDA: `Pseudo-S2 = 0.17071938`, `OOF = 0.15078350`

Leitura correta:

- no proxy de `Stage 2`, a reproducao local ja ficou melhor que o valor salvo no notebook;
- no `OOF`, ainda nao batemos o numero salvo.

## Variantes testadas no runner exato

Ranking por `Pseudo-S2 Brier`:

1. `extra_trees_stack`: `0.16845225`
2. `feature_plus_all_with_et`: `0.16999212`
3. `baseline_exact`: `0.17071938`
4. `recent_decay`: `0.17079675`
5. `adjusted_efficiency_plus`: `0.17148525`
6. `market_matchup_signals`: `0.17300550`

Observacoes:

- `ExtraTrees` foi a melhor adicao isolada para o criterio principal do notebook.
- combinar `ExtraTrees + features extras` melhorou bastante o `OOF` (`0.14875914`), mas nao superou `extra_trees_stack` no `Pseudo-S2`.
- aumentar o peso das temporadas recentes sozinho nao ajudou.
- sinais de road/neutral e matchup estilo mercado melhoraram `OOF`, mas pioraram o benchmark de `Stage 2`.

## Artefatos importantes

- comparacao consolidada: `artifacts/metastack_notebook_variants/variant_comparison.csv`
- melhor variante atual: `artifacts/metastack_notebook_variants/best_variant_summary.csv`
- baseline exato anterior: `artifacts/metastack_notebook_exact/notebook_exact_metrics.csv`
- prova contra a porta adaptada: `artifacts/metastack_notebook_exact/local_exact_vs_adapted_port.csv`

## O que usar daqui para frente

- se o objetivo for o benchmark principal do notebook, partir de `extra_trees_stack`;
- se o objetivo for explorar sinais novos sem perder muito `OOF`, usar `feature_plus_all_with_et` como branch secundaria;
- nao voltar para o notebook com EDA no caminho default de execucao.

## Experimentos de 2026-03-10

### Novas funcionalidades em `run_experiments.py`

- XGBoost adicionado como modelo opcional (`use_xgb_model=True`) via Pipeline(SimpleImputer + XGBClassifier)
- ExtraTrees adicionado ao pipeline regular (`use_extra_trees_regular=True`)
- Logit-space blending adicionado (`use_logit_blend=True`)
- Meta-ensemble script: `ensemble_submissions.py`

### Resultados dos novos configs (OOF ALL logloss)

| Config | ALL | M | W | Notas |
|--------|-----|---|---|-------|
| hybrid_best (baseline) | **0.4785** | 0.5347 | 0.4223 | Ainda o melhor |
| hybrid_et | 0.4796 | 0.5370 | 0.4221 | ExtraTrees nao ajudou M |
| hybrid_logit | 0.4812 | 0.5385 | 0.4239 | Logit blend piorou |
| hybrid_decay | 0.4817 | 0.5391 | 0.4244 | Recency decay piorou |
| hybrid_v2 (XGB+ET) | 0.4851 | 0.5399 | 0.4304 | XGB mais fraco, dilui blend |
| advanced_v2_men | 0.4846 | 0.5399 | 0.4292 | 5 modelos demais |

### Conclusoes

1. O pipeline principal ja esta bem otimizado — melhorias incrementais nao batem o best.
2. XGB funciona (~0.57 M) mas e o modelo mais fraco e dilui o ensemble.
3. ExtraTrees e competitivo mas nao supera LGB+CAT+LR blend com calibracao.
4. A melhor estrategia e **combinar pipelines diversos** (meta-ensemble).

### Metastack com submissao Stage 2 gerada

`extra_trees_stack` rodou com `--max-cell 8`:
- Pseudo-S2 Brier: 0.17132
- OOF Model Skill: 0.14812
- Submissao Stage 2 salva em `artifacts/metastack_notebook_variants/extra_trees_stack/submission_stage2.csv`

### Submissoes finais

1. `submission_FINAL_meta_ensemble.csv` — 50/50 logit blend (pipeline best + metastack ET)
2. `submission_FINAL_meta_ensemble_3way.csv` — 40/40/20 (+ hybrid_et)
3. `submission_stage2_hybrid_m_advanced__w_baseline_tuned_fast8.csv` — single best pipeline
