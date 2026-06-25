# Aula: storytelling da jornada ate o bracket day

Atualizado em `2026-03-13`.

## Como apresentar

Use os graficos em `artifacts/storytelling_aula_2026/` na ordem abaixo.

## Slide 1 - A jornada do pipeline

Abrir:

- `../artifacts/storytelling_aula_2026/01_trajetoria_pipeline.png`

Mensagem principal:

- comecamos no baseline calibrado;
- aumentar features sem criterio piorou;
- o salto veio de validacao correta + symmetric augmentation + separar M e W;
- o hybrid final fechou em `0.4729`, com metastack como trilho paralelo em `0.4715`.

Frase curta:

- "A historia nao foi sobre jogar mais complexidade no problema; foi sobre descobrir onde a complexidade ajudava e onde ela atrapalhava."

## Slide 2 - Por que separamos as trilhas por genero

Abrir:

- `../artifacts/storytelling_aula_2026/02_trilhas_por_genero.png`

Mensagem principal:

- no masculino, features avancadas + GLM realmente ajudaram;
- no feminino, a trilha simples calibrada venceu a avancada;
- a decisao de fazer um hybrid M/W nao foi estetica, foi empirica.

Frase curta:

- "O melhor modelo global nasceu quando paramos de forcar a mesma receita para os dois lados do problema."

## Slide 3 - O mercado entrou, mas nao resolveu sozinho

Abrir:

- `../artifacts/storytelling_aula_2026/03_componentes_holdout_2024_2025.png`

Mensagem principal:

- `goto` foi um sinal forte, mas nao ganhou sozinho em todo ano;
- `2024` pendeu para `hybrid`;
- `2025` aproximou `hybrid`, `metastack` e `goto`;
- isso empurrou a decisao para blend, nao para submissao unica.

Frase curta:

- "O sinal de mercado foi ouro, mas ouro misturado com o nosso modelo, nao em piloto automatico."

## Slide 4 - Como decidimos os pesos

Abrir:

- `../artifacts/storytelling_aula_2026/04_pesos_blend.png`

Mensagem principal:

- os pesos variaram bastante por ano;
- `2025` sozinho convidava uma aposta agressiva;
- `2024` puxava forte para `hybrid`;
- por isso o default do dia 15 virou o blend robusto de `38% goto`, `45% hybrid`, `17% metastack`.

Frase curta:

- "A decisao final foi anti-overfitting: preferimos o peso que sobrevive melhor a dois anos do que o peso que brilha em um ano so."

## Slide 5 - O que vamos fazer no bracket day

Abrir:

- `../artifacts/storytelling_aula_2026/05_plano_bracket_day.png`

Mensagem principal:

- regenerar `hybrid` com os dados oficiais;
- regenerar `metastack`;
- baixar e validar o `goto` de 2026;
- comparar os candidatos e subir em ordem de robustez.

Frase curta:

- "No dia do bracket, a ciencia vira operacao: reproduzir rapido, comparar certo e gastar os slots com disciplina."

## Fechamento

Resumo de 20 segundos:

1. testamos muita coisa, mas poucas ideias realmente melhoraram o baseline;
2. as melhores decisoes vieram de validacao temporal, separacao por genero e blend de sinais ortogonais;
3. o plano do dia 15 ja esta definido para reduzir correria e decisao emocional no deadline.

## Arquivos uteis

- `../artifacts/storytelling_aula_2026/storytelling_metrics.csv`
- `../docs/plano-selection-sunday-2026.md`
- `../docs/jornada-experimentos.md`
