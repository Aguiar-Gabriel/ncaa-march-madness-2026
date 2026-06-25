# Plano: duas stacks com base compartilhada

Status: proposta de implementacao futura.

## Resumo

A ideia e manter:

- uma **stack local** para iteracao rapida, sem notebook;
- uma **stack Kaggle** para score, com tuning mais pesado e ensemble;
- uma **base compartilhada** de dados, features e validacao para evitar divergencia entre o que testamos localmente e o que submetemos.

A regra central do plano e:

- nao criar dois pipelines independentes;
- criar um pipeline base com dois perfis de execucao.

## Objetivo

Permitir que o fluxo local seja rapido o suficiente para explorar e depurar, sem abrir mao da fidelidade estrutural com a stack Kaggle.

Em outras palavras:

- local para iterar;
- Kaggle para extrair score;
- core unico para nao termos dois sistemas diferentes.

## Arquitetura proposta

### Base compartilhada

O core compartilhado deve cuidar de:

- carregamento dos CSVs em `data/`;
- parsing de `SampleSubmissionStage1.csv` e `SampleSubmissionStage2.csv`;
- separacao de jogos masculinos e femininos;
- montagem de matchups `Team1` vs `Team2`;
- geracao de features por time e features diferenciais por matchup;
- validacao temporal por `Season`;
- escrita de submissao no formato `ID,Pred`.

### Dois perfis

O mesmo core deve expor dois perfis:

- `local`
- `kaggle`

O perfil `local` prioriza velocidade.

O perfil `kaggle` prioriza score.

## Features

### Core features

Essas features devem existir nas duas stacks, com mesma definicao:

- seed quando disponivel, com fallback quando nao estiver disponivel;
- Elo por time e temporada;
- win rate;
- average margin;
- average points scored;
- average points allowed;
- recent form;
- Pythagorean win rate;
- Massey no masculino, com fallback neutro no feminino;
- features diferenciais como `T1 - T2`.

### Expensive features

Essas entram so na stack Kaggle:

- Four Factors;
- strength of schedule;
- H2H com smoothing;
- conference strength;
- coach / tournament experience;
- interaction features;
- possiveis priors de seed matchup.

## Stack local

### Formato

Nao precisa ser notebook.

A proposta e usar CLI em Python, por exemplo:

- `train_local.py`
- `predict_local.py`

### Comportamento

A stack local deve:

- treinar um modelo por genero;
- usar so um booster por genero, preferencialmente `LightGBM`;
- usar hiperparametros fixos e leves;
- evitar `Optuna` no v1;
- evitar ensemble no v1;
- evitar calibracao isotonic no v1;
- usar cache de features para nao recomputar tudo a cada rodada.

### Papel da stack local

Ela serve para:

- validar pipeline;
- testar feature engineering;
- depurar parsing e schema;
- comparar metricas por temporada;
- gerar uma submissao local coerente.

Ela nao precisa maximizar leaderboard.

## Stack Kaggle

### Formato

Notebook fino, consumindo o repo como input do Kaggle.

A ideia e deixar o notebook responsavel por:

- importar o core compartilhado;
- ligar o perfil `kaggle`;
- rodar treino pesado;
- gerar `submission.csv`.

### Comportamento

A stack Kaggle deve:

- reaproveitar o mesmo core da local;
- ativar as expensive features;
- treinar modelos separados por genero;
- usar `LightGBM`, `XGBoost` e `CatBoost`;
- usar tuning pesado com `Optuna`;
- gerar OOF temporal por temporada;
- fazer blend por genero;
- calibrar probabilidades ao final;
- gerar previsoes para `Stage 1` e `Stage 2`.

## Regras de consistencia

Para o plano funcionar, algumas regras precisam ser mantidas:

- a stack Kaggle pode adicionar blocos caros, mas nao redefinir o significado das core features;
- o schema das core features precisa ser identico entre local e Kaggle;
- toda validacao precisa ser temporal;
- nada de split aleatorio;
- toda feature dependente de seed precisa aceitar seed ausente em 2026;
- o writer final de submissao precisa sempre seguir `ID,Pred`.

## Interfaces e saidas

### Entradas

- CSVs da competicao em `data/`
- configuracao do perfil: `local` ou `kaggle`
- escolha de `stage1` ou `stage2`

### Saidas

Local:

- metricas offline por genero;
- artefatos de modelo;
- cache de features;
- submissao local.

Kaggle:

- metricas offline do notebook;
- importancias / diagnosticos, se desejado;
- `submission.csv`
- opcionalmente arquivos separados para `stage1` e `stage2`

## Testes e criterios de aceite

O plano deve ser considerado bem implementado quando:

- o parsing de `ID` estiver correto;
- a separacao men/women estiver correta;
- o schema das core features for igual entre local e Kaggle;
- o pipeline lidar com seed ausente sem quebrar;
- a validacao for sempre temporal;
- a stack local rodar em tempo curto e previsivel;
- a stack Kaggle gerar submissao valida do zero;
- as previsoes finais nao tiverem `NaN`;
- as probabilidades estiverem clipadas para faixa segura.

## Assumptions

- a stack local e para iteracao, nao para score maximo;
- a stack Kaggle e onde entram ensemble e tuning pesado;
- o notebook Kaggle deve ser fino, nao o lugar principal da logica;
- o core compartilhado deve ser a fonte unica de verdade;
- o suporte a homens e mulheres deve continuar separado quando isso melhorar a qualidade do modelo.

## Decisao principal

Se formos implementar este plano depois, a decisao central ja fica travada:

**duas stacks, mas uma unica espinha dorsal de dados, features e validacao.**
