# Ideias diferenciais para ficar a frente na competicao

Status: documento de ideias e apostas.

## Leitura rapida

O baseline publico desta competicao ja esta relativamente claro:

- `seed + Elo + stats de temporada + validacao temporal`

Se quisermos ficar a frente, a vantagem dificilmente vira de:

- trocar `LightGBM` por outro booster sem mudar mais nada;
- jogar mais hiperparametro em cima de features medianas;
- copiar notebook publico quase inteiro.

A vantagem mais provavel vem de:

- melhor desenho de features;
- melhor separacao entre masculino e feminino;
- melhor calibracao;
- melhor uso da informacao mais recente da temporada;
- melhor processo de validacao e blend.

## Tese central

O que provavelmente diferencia nao e um unico truque.

E a combinacao de:

1. sinais mais fortes de forca relativa;
2. menos leakage;
3. probabilidades mais bem calibradas;
4. estrategia operacional melhor que a media.

## Onde da para ganhar de verdade

### 1. Tratar masculino e feminino como problemas parecidos, mas nao iguais

Isso ja aparece parcialmente nos notebooks, mas da para levar mais a serio.

Oportunidade:

- manter pipelines separados por genero;
- permitir features diferentes por genero;
- permitir pesos, janelas e hiperparametros diferentes;
- nao forcar o feminino a imitar a estrutura do masculino so porque o codigo fica mais bonito.

Por que pode diferenciar:

- o masculino tem `MMasseyOrdinals`;
- o feminino nao;
- a profundidade historica dos dados detalhados e diferente;
- a dinamica de upset e dominancia nao precisa ser a mesma.

## 2. Dar mais peso ao que aconteceu recentemente

Muita pipeline publica mistura tudo da mesma forma.

Oportunidade:

- weighting por recencia de temporada;
- weighting por recencia dentro da temporada;
- features de `last N games`;
- features de tendencia, nao so nivel medio.

Exemplos:

- Elo com carry entre temporadas e regressao a media;
- rolling efficiency recente;
- diferenca entre performance recente e performance do ano inteiro;
- momentum controlado para nao virar ruido puro.

Por que pode diferenciar:

- o torneio e jogado no fim do ano competitivo;
- sinal velho demais pode atrapalhar mais do que ajudar;
- times evoluem ou pioram durante a temporada.

### 3. Fazer melhor uso de box score detalhado

Muitos notebooks param em:

- media de pontos feitos;
- media de pontos sofridos;
- margem.

Oportunidade:

- Four Factors bem montados;
- net rating proxy;
- eficiencia ofensiva e defensiva;
- consistencia, variancia e ceiling/floor de performance;
- matchup de estilo entre equipes.

Exemplos de features uteis:

- eFG%
- TOV%
- ORB%
- FT Rate
- shot profile
- dependencia de bola de 3
- forca no rebote ofensivo vs fragilidade defensiva adversaria

Por que pode diferenciar:

- points per game sozinho e bruto demais;
- box score detalhado permite medir qualidade do jogo, nao so resultado.

### 4. Strength of schedule melhor que a media publica

Muita gente usa win rate ou margin sem corrigir direito a qualidade dos adversarios.

Oportunidade:

- media de Elo dos adversarios;
- media ponderada de Massey no masculino;
- schedule strength por janela recente;
- separar mando, neutro e visitante;
- performance contra top tiers.

Por que pode diferenciar:

- um 0.80 de win rate contra calendario fraco e muito diferente de 0.80 contra adversarios fortes;
- isso conversa diretamente com o salto entre temporada regular e torneio.

### 5. Priors especificos de seed sem virar seed-only

Seed sozinho nao ganha competicao.

Mas seed como prior continua forte.

Oportunidade:

- usar `SeedWinProb` como prior;
- usar historical upset rates por seed matchup;
- combinar prior de seed com Elo / efficiency;
- deixar o modelo aprender quando desviar do seed.

Por que pode diferenciar:

- protege contra previsoes absurdas;
- melhora robustez em confrontos com menos sinal;
- ajuda especialmente em rounds iniciais.

### 6. Calibracao como parte central, nao detalhe

Em competicao de probabilidade, calibracao e edge.

Oportunidade:

- comparar `sigmoid` vs `isotonic`;
- calibrar por genero;
- calibrar por round ou bucket de confianca;
- clipar com disciplina.

Por que pode diferenciar:

- varios participantes melhoram ranking local com modelos fortes, mas continuam mal calibrados;
- em leaderboard de probabilidade, estar menos confiante quando deve costuma pagar.

### 7. Ensemble de modelos realmente complementares

Ensemble so vale quando os membros erram de formas diferentes.

Oportunidade:

- `LightGBM` como backbone;
- `CatBoost` para comportamento diferente em tabular;
- `XGBoost` como terceiro angulo;
- um baseline linear como ancora;
- um prior Elo/seed explicito entrando no blend.

Por que pode diferenciar:

- nao depende de um unico fit;
- reduz variancia;
- costuma ajudar quando o conjunto de features mistura sinais fortes e ruidosos.

## Ideias menos obvias

### 8. Meta-features de incerteza e consistencia

Nao modelar so "quao bom e o time", mas tambem "quao confiavel e esse sinal".

Exemplos:

- desvio padrao da margem;
- desvio padrao de eficiencia;
- volatilidade recente;
- dependencia de poucos jogos fortes;
- gap entre metricas de nivel e metricas recentes.

Por que pode diferenciar:

- times inconsistentes talvez devam receber probabilidades menos extremas;
- isso conversa bem com calibracao.

### 9. Features de matchup, nao so de time

Boa parte dos notebooks constroi:

- time A forte;
- time B forte;
- diferenca A minus B.

Da para ir alem:

- forca de 3 pontos de A contra defesa de 3 de B;
- rebote ofensivo de A contra rebote defensivo de B;
- turnover pressure de A contra cuidado com a bola de B;
- desempenho em quadra neutra.

Por que pode diferenciar:

- o torneio e confronto direto;
- as melhores surpresas costumam vir de matchup, nao so de ranking global.

### 10. Modelos por fase ou por faixa de seed

Uma estrategia mais ousada:

- rounds iniciais e rounds finais podem obedecer dinamicas diferentes;
- matchups 1v16 nao parecem 4v5;
- feminino e masculino tambem nao distribuem upset do mesmo jeito.

Oportunidade:

- um modelo geral + ajustes por round;
- ou modelos auxiliares para buckets especificos.

Risco:

- pouca amostra;
- facil overfittar.

Mesmo assim, pode valer como camada leve, nao como sistema principal.

### 11. Dados externos publicos e bem integrados

Se respeitar as regras, isso pode ser uma alavanca.

Exemplos potenciais:

- rankings publicos adicionais;
- projections publicas;
- injury/news apenas se forem publicas e operacionais para todos;
- historicos externos com nomes mapeados por `MTeamSpellings` e `WTeamSpellings`.

Por que pode diferenciar:

- varios competidores param no dataset oficial;
- uma fonte externa boa e limpa pode fechar gaps importantes.

## O que provavelmente nao diferencia tanto

### 1. Hiperparametro por si so

Se a feature base for fraca, `Optuna` nao salva.

### 2. Mais modelos sem diversidade

Tres boosters treinados nas mesmas features e com o mesmo vies nao viram edge automaticamente.

### 3. H2H cru

Head-to-head pode ajudar, mas cru demais tende a ser:

- esparso;
- ruidoso;
- facil de supervalorizar.

Se entrar, melhor com smoothing e pouco peso.

### 4. Complexidade sem controle de leakage

Qualquer melhoria aparente some se a validacao estiver errada.

## Apostas priorizadas

### Apostas de alto retorno e custo razoavel

1. pipeline separado por genero
2. weighting por recencia
3. Four Factors / efficiency features
4. strength of schedule bem construida
5. calibracao forte
6. blend pequeno mas diverso

### Apostas de retorno medio

1. conference strength
2. coach / tournament experience
3. seed priors refinados
4. matchup features de estilo

### Apostas de alto risco

1. modelos por round
2. ajustes muito especificos por bucket de seed
3. H2H dominante
4. muitas fontes externas sem controle de qualidade

## Se eu tivesse que escolher so 5 frentes

Se o objetivo for maximizar chance de edge sem dispersar:

1. separar homens e mulheres de forma seria
2. melhorar recencia e momentum
3. usar box score detalhado para efficiency / Four Factors
4. reforcar strength of schedule
5. tratar calibracao e blend como parte do modelo

## Traduzindo isso para execucao

### Fase 1

- baseline forte com `LightGBM`
- validacao temporal limpa
- Elo + seed + margin + recent form + Pythagorean + Massey

### Fase 2

- adicionar Four Factors
- adicionar strength of schedule
- medir ganho real por genero

### Fase 3

- calibracao
- blend pequeno e diverso
- experimento com matchup features

### Fase 4

- testar ideias mais exoticas so se as anteriores estiverem estaveis

## Frase guia

Para ficar a frente nesta competicao, o edge mais provavel nao e "mais modelo", e sim **melhor representacao de forca relativa, melhor recencia, melhor calibracao e melhor disciplina de validacao**.
