# Notebooks base

Panorama dos notebooks encontrados em `base_notebooks/`.

## Leitura executiva

O conjunto local mostra um padrao bem claro:

- todo mundo transforma o problema em comparacao entre dois times;
- `seed`, `Elo` e estatisticas agregadas de temporada sao o nucleo comum;
- os notebooks mais fortes sobem o nivel com `Massey`, Four Factors, H2H, conferencia, coach e calibracao;
- hoje, no repo, o benchmark mais serio e reproduzivel passou a ser o `metastack`;
- a diferenca entre um baseline didatico e um pipeline serio esta mais em validacao temporal e calibracao do que no modelo em si.

## Panorama geral

### O que aparece com mais frequencia

- `SeedDiff`
- `EloDiff`
- margem media
- Pythagorean win rate
- rankings `Massey` no masculino
- features de forma recente
- `LightGBM`, `XGBoost`, `CatBoost`
- calibracao de probabilidade

### O que separa os notebooks mais fortes

- validacao por temporada
- ensemble
- selecao de features
- tuning com `Optuna`
- men and women tratados separadamente
- fallback quando falta seed ou quando algum bloco quebra

### Risco recorrente

- notebooks simples demais usam informacao fraca ou enviesada;
- notebooks rapidos treinam sem CV serio;
- alguns nomes de arquivo prometem mais do que o codigo realmente entrega.

## Notebook por notebook

| Notebook | Tipo | Features principais | Modelo | Validacao | Observacao pratica |
|---|---|---|---|---|---|
| `pairwise-outcome-reference-model.ipynb` | baseline minimo | ultimo confronto entre o par no mesmo `Season` | heuristica | nenhuma | bom para explicar formato de submissao, ruim como modelo |
| `eda-feature-engineerin-catboost-xgboost-lightgbm.ipynb` | baseline rapido | seed + stats agregadas simples | `LightGBM` | nenhuma | nome fala em varios boosters, mas o codigo treina so `LightGBM` |
| `beyond-seeds-lgbm-single-pythagoreanwr-eloncaa.ipynb` | notebook didatico forte | seed, Elo, Pythagorean WR, MOR, ranking medio, experiencia | `LightGBM` | `GroupKFold` por temporada | melhor notebook para aula de modelagem limpa |
| `evidence-ensemble.ipynb` | ensemble avancado | Elo, box score avancado, Massey, H2H, conference, coach, experience, priors | `LGB + XGB + CAT + LR` | temporal + OOF | mais sofisticado no desenho de pipeline |
| `0-1471-stage-2-metastack-madness-engine-eda.ipynb` | benchmark serio / metastack | Elo, adjusted efficiency, Massey PCA, H2H, conference, road/neutral, tournament priors | `HGB + LGB + CAT + LR` | temporal + pseudo-stage2 | melhor referencia atual de benchmark local; hoje ja roda no repo por copia quase literal |
| `elo-massey-ordinals-four-factors-ensemble.ipynb` | pipeline quase "producao" | Elo, Massey, Four Factors, SOS, momentum, conference, H2H, coach | `LGB + XGB + CAT + LR` | leave-one-season-out / por temporada | otimo mapa de features, mas o score salvo pede auditoria de leakage antes de virar benchmark |
| `calculate-elo-ratings.ipynb` | gerador de feature | Elo por temporada | Elo | Brier em torneio | utilitario, nao notebook de submissao final |
| `calculate-elo-ratings-new.ipynb` | gerador de feature | Elo por temporada | Elo | Brier em torneio | mesma familia do anterior, tambem exporta CSVs |

## Detalhes relevantes

### 1. `pairwise-outcome-reference-model.ipynb`

O notebook:

- abre `SampleSubmissionStage1.csv`;
- junta regular season, NCAA e secondary tournaments;
- normaliza o par para `LowID` e `HighID`;
- pega o ultimo encontro daquele par no mesmo ano;
- usa `1`, `0` ou `0.5` quando nao ha historico.

Interpretacao:

- excelente para mostrar como ler `ID` e produzir `submission.csv`;
- fraco como baseline competitivo;
- nao aprende forca geral do time, so memoria de confronto direto.

### 2. `eda-feature-engineerin-catboost-xgboost-lightgbm.ipynb`

O notebook monta:

- `Seed_Diff`
- `Seed_Strength_Diff`
- `Margin_Diff`
- `Pts_scored_Diff`
- `Pts_allowed_Diff`

Depois:

- treina um `LightGBM` para homens;
- treina outro `LightGBM` para mulheres;
- faz `clip` da predicao em `[0.01, 0.99]`.

Pontos bons:

- simples;
- rapido;
- bom para mostrar pipeline fim a fim em poucas features.

Pontos fracos:

- sem CV temporal;
- sem calibracao;
- `Win_pct` esta como placeholder no codigo e nem entra de verdade;
- o nome do arquivo promete CatBoost e XGBoost, mas o notebook nao treina esses modelos.

### 3. `beyond-seeds-lgbm-single-pythagoreanwr-eloncaa.ipynb`

Esse eh o melhor notebook para explicar "vibe coding sem bagunca".

Ele combina:

- EDA orientada a decisao de feature;
- `SeedDiff` e `SeedNum`;
- Elo;
- `Pythagorean Win Rate`;
- `MOR` e ranking medio;
- forma recente;
- experiencia de torneio;
- `LightGBM`;
- `GroupKFold` por `Season`;
- clipping em `[0.025, 0.975]`.

O proprio notebook enfatiza:

- por que `GroupKFold` por temporada evita leakage;
- por que calibracao importa;
- por que `SeedDiff` e `EloDiff` tendem a liderar feature importance.

Bom uso em aula:

- abrir este notebook como "baseline serio";
- depois mostrar como escalar para ensemble.

### 4. `evidence-ensemble.ipynb`

Eh o notebook mais "ML competition mode".

Stack principal:

- Elo com carry entre temporadas;
- estatisticas avancadas de box score;
- `MMasseyOrdinals`;
- H2H com prior bayesiano;
- coaching tenure;
- experience;
- conference strength;
- seed matchup prior;
- interacoes como `Elo_x_SeedDiff`, `Massey_x_Elo`, `EloSeedBlend`.

Modelagem:

- selecao de features leakage-safe;
- `Optuna TPE` para tuning;
- `LightGBM`, `XGBoost`, `CatBoost`, `LogisticRegression`;
- blend ponderado;
- calibracao isotonic sobre OOF.

Saidas reportadas pelo notebook:

- `Raw features: 234`
- `Selected 17 features`
- `LGB  LL=0.083785  Brier=0.026056`
- `XGB  LL=0.081430  Brier=0.025315`
- `CAT  LL=0.079936  Brier=0.024860`
- `LR   LL=0.091436  Brier=0.026146`
- `BLEND  LL=0.067165  Brier=0.021954`

Insight interessante:

- `H2H_WinRate` aparece como feature mais importante nas saidas mostradas;
- isso pode funcionar, mas pede cuidado porque confronto direto historico costuma ser esparso e ruidoso.

### 5. `0-1471-stage-2-metastack-madness-engine-eda.ipynb`

Esse notebook virou o benchmark mais importante do repo.

Pontos fortes:

- validacao temporal por liga;
- `Pseudo-S2 Brier` como proxy explicito de `Stage 2`;
- stack separada por homens e mulheres;
- foco em calibracao e meta-learner, nao so em feature importance;
- conjunto de features coerente com o que aparece nos notebooks fortes.

Hoje no repo ele ja roda de forma quase literal:

- reproducao local exata sem EDA: `Pseudo-S2 = 0.17071938`, `OOF = 0.15078350`;
- melhor variante validada ate agora: `extra_trees_stack` com `Pseudo-S2 = 0.16845225`;
- a variante `feature_plus_all_with_et` ficou com o melhor `OOF` entre as variantes testadas (`0.14875914`), mas nao foi a melhor em `Pseudo-S2`.

Leitura pratica:

- este notebook e a melhor referencia atual para benchmark honesto no repo;
- se o objetivo for melhorar score de `Stage 2`, o criterio principal deve continuar sendo `Pseudo-S2`;
- o caminho default local hoje ja pula a parte de EDA e entra direto no benchmark.

### 6. `elo-massey-ordinals-four-factors-ensemble.ipynb`

Esse continua sendo um dos notebooks mais ricos em stack e feature engineering.

Feature stack descrito no proprio notebook:

- Elo com regressao a media entre temporadas;
- Massey percentilado com sistemas como `POM`, `SAG`, `COL`, `DOL`, `MOR`, `WLK`, `RTH`;
- Four Factors;
- season stats;
- strength of schedule;
- momentum;
- conference;
- H2H;
- coach tournament win rate.

Modelagem:

- modelos separados para homens e mulheres;
- `LightGBM`, `XGBoost`, `CatBoost`, `LogisticRegression`;
- ensemble com peso inverso do erro;
- calibracao isotonic;
- fallback para submissao Elo-only se algo falhar.

Scores reportados pelo notebook:

- homens: `LGB 0.09777`, `XGB 0.08791`, `CAT 0.03687`, `LR 0.12321`, `Ens 0.05657`, `Cal 0.04052`
- mulheres: `LGB 0.10381`, `XGB 0.10237`, `CAT 0.02717`, `LR 0.10169`, `Ens 0.04953`, `Cal 0.02056`
- overall calibrated Brier: `0.03054`

Observacoes:

- o notebook ja gera `submission_stage1_v16.csv` e `submission_stage2_v16.csv`;
- continua sendo um dos melhores "mapas de onde o ecossistema serio esta indo";
- o score salvo no notebook nao deve ser tratado como benchmark honesto sem antes auditar a montagem das features e o risco de usar informacao de torneio fora do corte temporal.

### 7. `calculate-elo-ratings.ipynb` e `calculate-elo-ratings-new.ipynb`

Esses dois notebooks estao na categoria "feature factory".

Eles:

- calculam Elo ao longo da temporada;
- resumem por time e temporada;
- exportam `mens_elo_rating.csv` e `womens_elo_rating.csv`;
- reportam Brier no torneio.

Resultados visiveis nas saidas:

- homens: `Brier Score: 0.18700`
- mulheres: `Brier Score: 0.14709`

Leitura correta:

- servem para gerar feature util;
- nao sao, sozinhos, um pipeline final forte;
- fazem sentido como modulo reaproveitavel.

## Padroes tecnicos que se repetem

### Features mais recorrentes

- `SeedDiff`
- `EloDiff`
- margem media
- forma recente
- `MasseyMean` ou derivados
- experiencia de torneio

### Modelos mais recorrentes

- `LightGBM` domina os baselines e os pipelines intermediarios;
- `CatBoost` costuma aparecer bem nos ensembles mais fortes;
- `XGBoost` entra como segundo ou terceiro booster;
- `LogisticRegression` aparece como baseline linear e membro de ensemble.

### Probabilidade e calibracao

Quase sempre aparece um destes dois movimentos:

- clipping de probabilidade;
- calibracao via `Platt` ou `IsotonicRegression`.

Isso eh bom gancho didatico porque mostra que a competicao nao acaba no `fit()`.

## O que eu mostraria na aula

### Se a ideia for ir do simples ao bom

1. `pairwise-outcome-reference-model.ipynb`
2. `eda-feature-engineerin-catboost-xgboost-lightgbm.ipynb`
3. `beyond-seeds-lgbm-single-pythagoreanwr-eloncaa.ipynb`

### Se a ideia for mostrar maturidade competitiva

1. `beyond-seeds-lgbm-single-pythagoreanwr-eloncaa.ipynb`
2. `evidence-ensemble.ipynb`
3. `elo-massey-ordinals-four-factors-ensemble.ipynb`

### Se a ideia for reaproveitar partes prontas

1. `calculate-elo-ratings-new.ipynb` para Elo
2. `beyond-seeds-lgbm-single-pythagoreanwr-eloncaa.ipynb` para validacao e narrativa
3. `evidence-ensemble.ipynb` para features avancadas e blend

## Resumo em uma frase

Os notebooks locais mostram que o baseline moderno dessa competicao ja nao eh "seed only": eh `seed + Elo + estatisticas de temporada`, e o salto competitivo vem de validacao temporal, calibracao e ensemble.
