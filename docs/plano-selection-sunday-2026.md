# Plano: Selection Sunday 2026

Atualizado em `2026-03-13`.

## Objetivo

Deixar o repo pronto para `15/03/2026`, quando o bracket oficial e as tabelas publicas do `goto_conversion` devem ficar disponiveis.

O foco do dia e:

- regenerar as submissoes base com os dados oficiais de 2026;
- gerar a submissao `goto`;
- montar candidatos de blend com pesos ja testados em `2024` e `2025`;
- comparar rapidamente os candidatos antes de escolher as submissoes do dia.

## O que precisa existir no dia

Arquivos esperados:

- `data/SampleSubmissionStage2.csv`
- `artifacts/submission_stage2_hybrid_m_advanced_sym_aug_glm__w_baseline_sym_aug_glm.csv`
- `artifacts/submission_stage2_metastack_reference.csv`
- `data/external/mensProbabilitiesTable2026.csv`
- `data/external/womensProbabilitiesTable2026.csv`

## Ordem de execucao

### 1. Regenerar o hybrid principal

```bash
python run_experiments.py --only hybrid_m_advanced_sym_aug_glm__w_baseline_sym_aug_glm
```

Saida esperada:

- `artifacts/submission_stage2_hybrid_m_advanced_sym_aug_glm__w_baseline_sym_aug_glm.csv`

### 2. Regenerar o metastack de referencia

```bash
python run_experiments.py --only metastack_reference
```

Saida esperada:

- `artifacts/submission_stage2_metastack_reference.csv`

Observacao:

- se quiser comparar com o notebook quase literal, rodar tambem:

```bash
python run_metastack_notebook_exact.py --variant extra_trees_stack --max-cell 8
```

### 3. Baixar e gerar o goto de 2026

```bash
python selection_sunday_2026.py --download-goto
```

Esse comando:

- baixa `mensProbabilitiesTable2026.csv` e `womensProbabilitiesTable2026.csv`;
- gera `artifacts/selection_sunday_2026/submission_goto_2026.csv`;
- monta candidatos de blend;
- salva diagnosticos comparativos.

## Candidatos preparados

O runner `selection_sunday_2026.py` gera estes arquivos:

- `candidate_pure_hybrid_2026.csv`
- `candidate_pure_metastack_2026.csv`
- `candidate_pure_goto_2026.csv`
- `candidate_robust_2yr_logit_2026.csv`
- `candidate_simple_2yr_goto_hybrid_logit_2026.csv`
- `candidate_aggressive_2025_goto_metastack_prob_2026.csv`

## Pesos que entram no dia 15

### Candidato robusto em 2 anos

Backtest exato em holdout real `2024 + 2025`:

- metodo: `logit_mean`
- pesos: `38% goto`, `45% hybrid`, `17% metastack`

Leitura:

- melhor compromisso entre o ano em que `goto + metastack` dominou (`2025`) e o ano em que `goto + hybrid` foi melhor (`2024`).

### Candidato simples em 2 anos

Backtest exato em holdout real `2024 + 2025`:

- metodo: `logit_mean`
- pesos: `37% goto`, `63% hybrid`

Leitura:

- fallback simples se o metastack parecer instavel no dia.

### Candidato agressivo puxado por 2025

Backtest exato em holdout real `2025`:

- metodo: `prob_mean`
- pesos: `43% goto`, `57% metastack`

Leitura:

- candidato de maior variancia;
- util se o `goto` de 2026 vier forte e alinhado com o metastack.

## O que olhar antes de submeter

Abrir:

- `artifacts/selection_sunday_2026/candidate_summary_2026.csv`
- `artifacts/selection_sunday_2026/candidate_pairwise_2026.csv`
- `artifacts/selection_sunday_2026/candidate_top_disagreements_2026.csv`

Checklist rapido:

- `pure_goto` nao pode estar com massa excessiva em `0.5`;
- `robust_2yr_logit` precisa ter faixa e desvio padrao razoaveis;
- se `aggressive_2025_goto_metastack_prob` estiver quase igual ao `pure_metastack`, o `goto` veio fraco;
- se `pure_goto` estiver muito diferente de tudo e com distribuicao plausivel, vale manter uma submissao agressiva;
- olhar os maiores desacordos em `candidate_top_disagreements_2026.csv`.

## Estrategia de submissao recomendada

Se so houver `1` submissao final:

- priorizar `candidate_robust_2yr_logit_2026.csv`

Se houver espaco para `3` tentativas no dia:

1. `candidate_robust_2yr_logit_2026.csv`
2. `candidate_simple_2yr_goto_hybrid_logit_2026.csv`
3. `candidate_aggressive_2025_goto_metastack_prob_2026.csv`

## Riscos conhecidos

- o `goto` historico de `2024` exigiu alias de nomes para mapear alguns times;
- `2025` favoreceu mais `metastack`, enquanto `2024` favoreceu mais `hybrid`;
- por isso o peso default do dia nao deve ser guiado por um ano so.
