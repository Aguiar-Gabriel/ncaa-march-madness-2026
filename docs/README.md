# Base de referencia

Material rapido para contextualizar a competicao `March Machine Learning Mania 2026` e mapear o que aparece nos notebooks em `base_notebooks/`.

## Ordem de leitura

Se voce tem 5 minutos:

1. Leia `competicao-e-dados.md`.
2. Leia `notebooks-base.md`.

Se voce tem 10 a 15 minutos:

1. Leia `competicao-e-dados.md`.
2. Leia `regras-rapidas.md`.
3. Leia `notebooks-base.md`.

## Arquivos

- `competicao-e-dados.md`: pitch pronto da competicao, formato da submissao, estrutura do dataset e implicacoes praticas.
- `regras-rapidas.md`: regras que importam no dia a dia da competicao.
- `notebooks-base.md`: panorama dos notebooks enviados para `base_notebooks`, com stack, features, validacao e riscos.
- `registro-experimentos.md`: anotacoes curtas do estado atual do repo, defaults e benchmarks mais recentes.
- `ideias-diferenciais-competicao.md`: ideias de edge competitivo para ir alem do baseline publico.
- `plano-selection-sunday-2026.md`: checklist operacional para `15/03/2026`, com blends e diagnosticos preparados para a liberacao das tabelas do `goto`.

## Planos

- `plano-duas-stacks-local-kaggle.md`: proposta de arquitetura com uma base compartilhada, uma stack local rapida e uma stack Kaggle pesada.
- `plano-stack-unica-simples.md`: proposta alternativa mais enxuta, com uma stack unica e um modelo principal sem ensemble.
- `plano-selection-sunday-2026.md`: plano de execucao do dia do bracket oficial.

## Uso rapido em aula

- Para abrir a aula: use a secao `Pitch pronto` em `competicao-e-dados.md`.
- Para explicar o problema: use `O que precisa ser previsto`.
- Para mostrar maturidade de modelagem: use `Panorama geral` e `O que eu mostraria na aula` em `notebooks-base.md`.
- Para ver o que realmente esta valendo hoje no repo: use `registro-experimentos.md`.

## Contexto local deste repo

Os arquivos em `data/` mostram que:

- o dataset local contem homens e mulheres;
- a temporada regular de 2026 no repo vai ate `DayNum=93` para homens e mulheres;
- o arquivo `MMasseyOrdinals.csv` local tambem vai ate `RankingDayNum=93` em 2026;
- `SampleSubmissionStage1.csv` tem `519144` matchups;
- `SampleSubmissionStage2.csv` tem `132133` matchups.

Hoje, os benchmarks mais uteis deste repo estao em dois trilhos:

- `run_experiments.py`: melhor default local do pipeline proprio do repo.
- `run_metastack_notebook_exact.py`: reproducao quase literal do notebook `0-1471-stage-2-metastack-madness-engine-eda.ipynb`, agora sem rodar EDA por default e com variantes controladas.
