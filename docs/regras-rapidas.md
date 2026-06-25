# Regras rapidas

Resumo pragmatico das regras copiadas da pagina da competicao para nao tropecar em detalhe operacional.

## Essencial

- patrocinador: `Google LLC`
- premiacao total: `USD 50,000`
- licenca dos dados: `CC BY 4.0`
- tamanho maximo do time: `5`
- limite diario de submissao: `5`
- numero de submissoes finais para julgamento: `1`

## O que pode e o que nao pode

### Pode

- usar dados externos;
- usar modelos externos;
- usar AutoML;
- usar LLMs e ferramentas pagas se o custo for razoavel e acessivel aos demais participantes;
- compartilhar codigo publicamente.

### Nao pode

- usar mais de uma conta Kaggle;
- participar em mais de um time ao mesmo tempo;
- compartilhar codigo de forma privada fora do time;
- compartilhar dados da competicao com quem nao aceitou formalmente as regras.

## Dados externos

O texto das regras permite dados externos, desde que eles sejam:

- publicos;
- igualmente acessiveis;
- sem custo relevante para os outros competidores;
- ou enquadrados no criterio de razoabilidade do host.

Leitura pratica:

- Kaggle, GitHub, NCAA public data e rankings publicos entram bem;
- dataset proprietario caro demais pode virar problema;
- custo de ferramenta tambem conta.

## Compartilhamento de codigo

Durante a competicao:

- compartilhamento privado fora do time nao pode;
- compartilhamento publico pode, desde que seja no ecossistema Kaggle da competicao;
- se voce publicar codigo publico da competicao, ele e tratado como open source sob licenca aprovada pela OSI e sem restricao de uso comercial.

## Team merge

Merge de times e permitido, mas:

- o time combinado nao pode passar de `5` pessoas;
- o total de submissions dos times precisa respeitar o limite acumulado ate a data do merge;
- o merge precisa acontecer antes do prazo especifico de merge ou do prazo final.

## Obrigacoes do vencedor

Se ganhar:

- precisa publicar um write-up detalhado;
- o write-up deve permitir reproducao da abordagem;
- pode ser exigido repo com codigo e instrucoes completas.

## Regras que impactam uma aula ou demo

### 1. Nao ensine workflow baseado em vazamento

Mesmo que gere score melhor localmente, isso vira mau habito para competicao.

### 2. Se for usar dado externo em aula, escolha algo obviamente publico

Exemplos seguros:

- rankings publicos;
- estatisticas abertas;
- dados historicos abertos de NCAA;
- notebooks publicos do proprio Kaggle.

### 3. Se for reaproveitar notebook publico, cite a origem

Nao e so etiqueta. Tambem ajuda na reproducao do experimento.

## Checklist operacional

- conferir qual arquivo esta ativo para submissao agora
- nao assumir seed de 2026 antes do Selection Sunday
- manter previsoes como probabilidades
- documentar features externas
- evitar qualquer compartilhamento privado fora do time

