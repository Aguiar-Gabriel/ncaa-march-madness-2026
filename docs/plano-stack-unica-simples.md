# Plano: stack unica simples

Status: proposta de implementacao futura.

## Resumo

Esta proposta e a alternativa enxuta ao plano de duas stacks.

A ideia aqui e manter:

- uma **stack unica** para local e Kaggle;
- um **core simples e direto**;
- um **modelo principal por genero**, sem ensemble no v1;
- o minimo de complexidade operacional para chegar rapido em um baseline serio e sustentavel.

Essa abordagem e boa se a prioridade for:

- implementar rapido;
- reduzir manutencao;
- manter comportamento identico entre local e Kaggle;
- evitar gastar tempo cedo demais com tuning pesado e blend.

## Objetivo

Construir um pipeline unico que rode:

- localmente para treino, validacao e geracao de submissao;
- no Kaggle com adaptacao minima;
- com o mesmo conjunto de features e a mesma logica de treino.

Em vez de separar perfis local e Kaggle logo de cara, a proposta e:

- acertar primeiro um pipeline limpo;
- depois, se fizer sentido, evoluir para uma stack mais pesada.

## Arquitetura proposta

### Pipeline unico

O pipeline deve concentrar em um mesmo fluxo:

- carregamento dos CSVs da competicao;
- parsing de `SampleSubmissionStage1.csv` e `SampleSubmissionStage2.csv`;
- separacao entre masculino e feminino;
- geracao de features por time;
- geracao de features diferenciais por matchup;
- treino por genero;
- validacao temporal por `Season`;
- escrita de submissao no formato `ID,Pred`.

### Dois modos de execucao, mesma logica

Mesmo sendo uma stack unica, ainda vale ter dois modos leves:

- `train`
- `predict`

Mas sem mudar arquitetura, set de features ou familia de modelo entre local e Kaggle.

## Features

### Features do v1

O plano simples deve focar em sinais fortes e baratos:

- seed quando disponivel;
- Elo por time e temporada;
- win rate;
- average margin;
- average points scored;
- average points allowed;
- recent form;
- Pythagorean win rate;
- Massey no masculino;
- features diferenciais `T1 - T2`.

### Features fora do v1

Nao entram no primeiro corte:

- ensemble;
- `Optuna`;
- `CatBoost` e `XGBoost`;
- H2H como feature central;
- coach features;
- conference strength mais elaborada;
- Four Factors completos, se isso atrasar a entrega.

A regra aqui e simples:

- preferir sinais robustos e baratos;
- adiar tudo que aumente muito a manutencao.

## Modelo

### Modelo principal

Usar um **modelo unico por genero**, preferencialmente `LightGBM`.

Motivos:

- funciona bem para tabular;
- lida bem com `NaN`;
- treina rapido;
- ja apareceu como base consistente nos notebooks analisados.

### Hiperparametros

No v1:

- hiperparametros fixos;
- sem busca automatica;
- foco em reproducibilidade e tempo curto de execucao.

### Calibracao

Pode existir, mas deve ser tratada como opcional.

Se entrar no v1, deve ser algo simples:

- clipping de probabilidade;
- calibracao leve apenas se nao complicar muito o pipeline.

## Interface proposta

### Formato

Pode ser implementado como CLI em Python.

Exemplo de comandos:

- `train.py --stage stage1`
- `predict.py --stage stage1`
- `predict.py --stage stage2`

### Adaptacao para Kaggle

No Kaggle, o ideal e:

- ou rodar os mesmos scripts;
- ou ter um notebook fino que apenas chama essa mesma logica.

Mas o notebook nao deve reinventar a pipeline.

## Regras de consistencia

Esse plano depende de manter:

- as mesmas features entre local e Kaggle;
- o mesmo pre-processamento entre local e Kaggle;
- a mesma familia de modelo entre local e Kaggle;
- validacao sempre temporal;
- fallback para seed ausente quando necessario;
- submissao sempre em `ID,Pred`.

## Saidas esperadas

### Treino

- metricas por genero;
- metricas por temporada de validacao;
- artefato do modelo;
- opcionalmente cache de features.

### Predicao

- submissao valida para `stage1` ou `stage2`;
- probabilidades clipadas;
- sem `NaN`.

## Testes e criterios de aceite

O plano deve ser considerado bem implementado quando:

- o parsing de `ID` estiver correto;
- a separacao men/women estiver correta;
- a validacao for temporal;
- o pipeline rodar de ponta a ponta localmente;
- o mesmo pipeline puder ser levado ao Kaggle sem mudar a logica principal;
- `stage1` e `stage2` gerarem CSVs validos;
- as probabilidades estiverem em faixa segura;
- o tempo de treino estiver adequado para iteracao.

## Assumptions

- o melhor primeiro passo nao e maximizar leaderboard; e estabilizar uma pipeline boa;
- um bom `LightGBM` com features fortes ja e suficiente para um baseline serio;
- ensemble cedo demais aumenta custo cognitivo e de manutencao;
- se essa stack saturar, ela pode depois virar a base do plano de duas stacks.

## Decisao principal

Se formos implementar esta alternativa, a decisao ja fica travada:

**primeiro um pipeline unico, simples, coerente e reproduzivel; depois pensamos em empilhar complexidade.**
