# Competicao e dados

## O que e

`March Machine Learning Mania 2026` eh uma competicao do Kaggle para prever resultados do torneio NCAA de basquete universitario de 2026.

O problema nao eh "adivinhar campeao". O problema eh:

- para cada confronto possivel, prever a probabilidade de o time de menor `TeamID` vencer;
- entregar isso em um arquivo de submissao no formato `ID,Pred`.

O dataset mistura:

- competicao masculina, com prefixo `M`;
- competicao feminina, com prefixo `W`;
- alguns arquivos compartilhados, como `Cities.csv` e `Conferences.csv`.

## Pitch pronto

### Pitch de 30 segundos

"Essa competicao pede um modelo que estime a probabilidade de vitoria em confrontos do March Madness. O dataset junta historico de jogos, seeds, box score, conferencias e rankings publicos. O desafio real nao eh classificar vencedor seco, e sim montar features de forca relativa entre dois times sem vazar informacao do futuro."

### Pitch de 2 minutos

"A competicao usa historico de NCAA masculina e feminina. Os arquivos `M*` sao do masculino, os `W*` do feminino. O modelo nao recebe um jogo pronto com label; ele precisa aprender comparacoes entre dois times e devolver uma probabilidade para cada matchup do sample submission. O dataset base tem seeds historicas, resultados da temporada regular, resultados do torneio, box score detalhado, cidades, conferencias, coaches e, no caso masculino, `MMasseyOrdinals`, que traz rankings publicos como POM, SAG e MOR. Na pratica, a maior parte dos notebooks converte tudo isso em features diferenciais entre `Team1` e `Team2`: seed diff, elo diff, margem media, eficiencia, forca de conferencia, experiencia de torneio e por ai vai. O ponto tecnico mais importante eh evitar leakage temporal: validar por temporada, nunca com split aleatorio."

## O que precisa ser previsto

Cada linha da submissao tem:

- `ID = SSSS_XXXX_YYYY`
- `SSSS`: temporada
- `XXXX`: menor `TeamID`
- `YYYY`: maior `TeamID`
- `Pred`: probabilidade de o time `XXXX` vencer

Implicacao pratica:

- o problema eh de comparacao par-a-par;
- a feature engineering quase sempre vira "forca do time 1 menos forca do time 2";
- previsao binaria seca nao basta; precisa de probabilidade bem calibrada.

## Stage 1 vs Stage 2

Pelo dataset local:

- `SampleSubmissionStage1.csv`: `519144` matchups
- `SampleSubmissionStage2.csv`: `132133` matchups

Distribuicao local:

| Arquivo | Temporadas | Matchups masculinos | Matchups femininos |
|---|---:|---:|---:|
| `SampleSubmissionStage1.csv` | 2022, 2023, 2024, 2025 | 261013 | 258131 |
| `SampleSubmissionStage2.csv` | 2026 | 66430 | 65703 |

Leitura pratica:

- `Stage 1` serve bem para testar pipeline e validacao em temporadas recentes;
- `Stage 2` eh o alvo final de 2026;
- antes do Selection Sunday de `15 de marco de 2026`, os seeds de 2026 ainda nao aparecem nos arquivos locais.

## Snapshot local do dataset

### Cobertura por arquivo

| Arquivo | Linhas | Colunas | Faixa de temporadas |
|---|---:|---:|---|
| `MTeams.csv` | 381 | 4 | n/a |
| `WTeams.csv` | 379 | 2 | n/a |
| `MSeasons.csv` | 42 | 6 | 1985-2026 |
| `WSeasons.csv` | 29 | 6 | 1998-2026 |
| `MRegularSeasonCompactResults.csv` | 196823 | 8 | 1985-2026 |
| `WRegularSeasonCompactResults.csv` | 140825 | 8 | 1998-2026 |
| `MRegularSeasonDetailedResults.csv` | 122775 | 34 | 2003-2026 |
| `WRegularSeasonDetailedResults.csv` | 85505 | 34 | 2010-2026 |
| `MNCAATourneyCompactResults.csv` | 2585 | 8 | 1985-2025 |
| `WNCAATourneyCompactResults.csv` | 1717 | 8 | 1998-2025 |
| `MNCAATourneyDetailedResults.csv` | 1449 | 34 | 2003-2025 |
| `WNCAATourneyDetailedResults.csv` | 961 | 34 | 2010-2025 |
| `MNCAATourneySeeds.csv` | 2626 | 3 | 1985-2025 |
| `WNCAATourneySeeds.csv` | 1744 | 3 | 1998-2025 |
| `MMasseyOrdinals.csv` | 5761702 | 5 | 2003-2026 |
| `MGameCities.csv` | 90684 | 6 | 2010-2026 |
| `WGameCities.csv` | 87353 | 6 | 2010-2026 |

### Estado da temporada 2026 no repo

No snapshot local:

- `MRegularSeasonCompactResults.csv`: `3893` jogos de 2026, ate `DayNum=93`
- `WRegularSeasonCompactResults.csv`: `3797` jogos de 2026, ate `DayNum=93`
- `MMasseyOrdinals.csv`: `195909` linhas de 2026, ate `RankingDayNum=93`

Isso conversa com a descricao do Kaggle copiada para este repo: os arquivos estao completos ate `4 de fevereiro de 2026` e devem receber update perto do torneio.

## Arquivos que mais importam

### Para um baseline rapido

- `MNCAATourneySeeds.csv` e `WNCAATourneySeeds.csv`
- `MRegularSeasonCompactResults.csv` e `WRegularSeasonCompactResults.csv`
- `SampleSubmissionStage1.csv`
- `SampleSubmissionStage2.csv`

### Para um modelo melhor

- `MRegularSeasonDetailedResults.csv` e `WRegularSeasonDetailedResults.csv`
- `MMasseyOrdinals.csv`
- `MTeamConferences.csv` e `WTeamConferences.csv`
- `MTeamCoaches.csv`
- `MNCAATourneyCompactResults.csv` e `WNCAATourneyCompactResults.csv`

### Para enriquecer features

- `MConferenceTourneyGames.csv` e `WConferenceTourneyGames.csv`
- `MGameCities.csv` e `WGameCities.csv`
- `MTeamSpellings.csv` e `WTeamSpellings.csv`
- `MNCAATourneySlots.csv`, `WNCAATourneySlots.csv`, `MNCAATourneySeedRoundSlots.csv`

## O que os arquivos permitem modelar

### Features faceis

- seed numerico
- win rate
- media de pontos marcados
- media de pontos sofridos
- margem media

### Features que sobem o nivel

- Elo por time e por temporada
- Pythagorean win rate
- Four Factors: eFG, TOV, ORB, FT Rate
- formas recentes: ultimos N jogos
- strength of schedule
- experiencia de torneio
- coach tournament record
- forca da conferencia
- rankings Massey no masculino

## Implicacoes de modelagem

### 1. Masculino e feminino nao sao simetricos

- o masculino tem `MMasseyOrdinals.csv`;
- o feminino nao tem um equivalente direto;
- box score detalhado comeca em anos diferentes.

### 2. Seeds de 2026 ainda nao estao no repo local

Logo:

- para `Stage 2`, qualquer pipeline dependente de seed precisa de fallback ou de update posterior;
- ate sair o bracket oficial, o modelo precisa sobreviver com sinais de temporada regular.

### 3. Validacao aleatoria eh erro conceitual

Se o split mistura temporadas, o modelo ve padroes futuros quando valida temporadas passadas.

O ideal para aula e para experimento serio:

- `GroupKFold` por `Season`;
- ou leave-one-season-out;
- ou train em temporadas antigas e valida em uma temporada futura.

### 4. O dataset pede probabilidade, nao classe

Em aula, vale bater nesta tecla:

- predicao 0.51 e 0.99 nao sao a mesma coisa;
- calibracao importa;
- clipping de probabilidade aparece em varios notebooks para reduzir erro catastrofico.

## O que eu usaria como frase de transicao para o codigo

"Agora que o problema esta claro, o trabalho vira transformar historico de temporada em forca relativa entre dois times. A maior parte dos notebooks faz isso via features diferenciais, depois treina um modelo tabular para estimar probabilidade."

