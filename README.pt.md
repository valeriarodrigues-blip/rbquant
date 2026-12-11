# rbquant

[![testes](https://github.com/valeriarodrigues-blip/rbquant/actions/workflows/testes.yml/badge.svg)](https://github.com/valeriarodrigues-blip/rbquant/actions/workflows/testes.yml)
[![Licença: MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![DOI](https://zenodo.org/badge/github/1485075569.svg)](https://doi.org/10.5281/zenodo.25064822)

**Avaliação reprodutível de sensores virtuais baseados em redes bayesianas discretas quantizadas, sob ausência de entradas.**

[Read in English](README.md)

O `rbquant` é uma ferramenta em Python que, a partir de uma série temporal em CSV e de um arquivo de configuração YAML, executa um protocolo completo de avaliação de sensores virtuais (*soft sensors*) baseados em redes bayesianas (RBs) discretas. Ela foi pensada para engenheiros de processo e pesquisadores: depois da instalação, todo o fluxo é conduzido pela linha de comando ou por um painel web local, sem necessidade de programar.

![Reprodução temporal no painel: dados de teste da turbina a gás com a entrada AT desligada](docs/painel.png)

*Reprodução temporal dos dados de teste da turbina a gás (base pública da UCI) com a entrada AT desligada no trecho sombreado. A rede em 8 bits mantém a estimativa estável, enquanto a regressão linear com imputação pela média se desvia.*

## Funcionalidades

- **Validação temporal sem vazamento de informação.** Avaliação por origem móvel (*rolling origin*): cada dobra treina apenas com dados anteriores ao bloco de teste, com intervalo de separação configurável na fronteira. Discretização, escolha de intervalos e aprendizado usam só o treino.
- **Escolha automática da discretização.** Os números de intervalos das entradas e do alvo são escolhidos por validação interna (80% iniciais do treino para ajuste, 20% finais para avaliação), sem usar o teste.
- **Aprendizado da rede.** Estrutura por *hill climbing* com critério BIC e limite de pais por nó; tabelas de probabilidade condicional (CPTs) por máxima verossimilhança.
- **CPTs em precisão reduzida.** As tabelas são armazenadas de fato em `float64`, `float32`, `float16` ou inteiros de 8 bits sem sinal (`uint8`), e o tamanho reportado é o ocupado em memória.
- **Motor de inferência próprio.** Inferência exata e vetorizada no formato de cada tabela; no formato `uint8`, as pontuações da posterior são calculadas em aritmética inteira, sem transbordamento.
- **Simulação sistemática de entradas ausentes.** Avalia todas as combinações de até *m* entradas ausentes. A RB marginaliza as ausentes; as linhas de base usam imputação pela média; um banco de regressões lineares (um modelo por subconjunto de entradas) serve de referência.
- **Linhas de base.** Regressão linear, floresta aleatória e MLP (scikit-learn), avaliadas no mesmo protocolo.
- **Métricas e incerteza.** MAE, RMSE, MAPE, R², tamanho das CPTs, diferença entre formatos, e cobertura e largura dos intervalos preditivos de 90%. Comparação estatística por teste de Wilcoxon pareado por cenário.
- **Painel web local e bilíngue (PT/EN).** Fluxo em etapas numeradas (dados → treinar e avaliar → queda de sensores → tempo real). Gráficos de erro por modelo, tamanho × erro, erro por dobra temporal, calibração dos intervalos, peso de cada entrada e mapa de calor dos pares de entradas ausentes. O grafo da rede destaca o manto de Markov do alvo e deixa em cinza os sensores desligados. A reprodução em tempo real mostra faixas de 50% e 90%, um gráfico de pontos por quantil da estimativa atual e um selo de estado (OK / Atenção / Sem suporte).
- **Relatório HTML.** `python -m rbquant relatorio` grava uma página única com os resultados agregados (sem os dados brutos), que abre em qualquer navegador. O painel tem um botão para baixar o mesmo relatório. [Veja relatórios de exemplo](https://valeriarodrigues-blip.github.io/rbquant/).
- **Reprodutibilidade.** Configuração registrada em YAML, sementes fixas e resultados gravados em CSV e JSON.

## Instalação

Requer Python 3.11 ou mais recente (testado com o 3.13).

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

A primeira instalação baixa cerca de 1 GB, porque o pgmpy depende do PyTorch.

## Uso rápido

```bash
# 1. Gerar a configuração a partir de um CSV (detecta separador, decimal e coluna de data/hora)
python -m rbquant novo dados.csv --alvo y

# 2. Conferir dados e configuração
python -m rbquant verificar configs/minha_base.yaml

# 3. Executar o protocolo completo (acrescente --rapido para uma divisão única 80/20)
python -m rbquant rodar configs/minha_base.yaml

# 4. Abrir o painel no navegador
python -m rbquant painel

# 5. (opcional) Gravar um relatório HTML dos resultados (--idioma en para inglês)
python -m rbquant relatorio configs/minha_base.yaml
```

O painel roda apenas na máquina local: o servidor só aceita conexões do próprio computador e nenhum dado é enviado à internet, o que permite usá-lo com dados industriais confidenciais.

## Configuração

Cada base é descrita por um arquivo YAML. Apenas `nome`, `dados` e `alvo` são obrigatórios; os demais campos têm valores padrão. O arquivo `configs/exemplo_comentado.yaml` mostra todas as opções.

```yaml
nome: turbina_gas_uci
dados: ../exemplos/turbina_gas_uci.csv
alvo: NOX
entradas: [AT, AP, AH, AFDP, GTEP, TIT, TAT, TEY, CDP]
gerar: {}                         # atributos derivados, ex.: atrasos: {corrente: [1, 2]}
validacao: {dobras: 5, frac_treino_inicial: 0.5, intervalo: 10}
bins_entrada: [3, 5, 8, 10, 12]   # lista: escolhidos por validação interna
bins_alvo: [3, 5, 8, 12, 16]
tipos: [float64, float32, float16, uint8]   # tabelas uint8 usam inferência inteira
falhas_max: 2                     # cenários com 1 ou 2 entradas ausentes
linhas_de_base: [regressao_linear, floresta, mlp]
```

Atributos derivados (atrasos, médias e desvios móveis) declarados em `gerar` são calculados apenas com valores passados.

## Exemplos com dados públicos

A pasta `exemplos/` traz uma planta sintética e duas bases públicas do UCI Machine Learning Repository, com as configurações em `configs/`. As fontes e licenças estão em `exemplos/FONTES.md`.

| Base | Registros | Entradas | Alvo |
|---|---|---|---|
| Planta sintética (dados inventados) | – | corrente do motor e pressão, separador `;`, vírgula decimal, uma coluna de texto | vazão, com tempo morto de 20 s |
| Gas Turbine CO and NOx Emission | 36.733 | 9 variáveis ambientais e de processo | NOx |
| Air Quality | 7.344 (após remover ausências) | 5 sensores de óxido metálico, temperatura e umidades | CO (analisador de referência) |

```bash
python -m rbquant rodar configs/turbina_gas_uci.yaml
python -m rbquant rodar configs/qualidade_ar_uci.yaml
```

Com a configuração padrão, o protocolo completo leva cerca de 1 minuto na base de qualidade do ar e 4 minutos na da turbina, dependendo do computador.

## Saídas

Cada execução grava na pasta de resultados da base (`resultados_<nome>/`):

- métricas por dobra, modelo e formato numérico (CSV);
- métricas por cenário de ausência de entradas (CSV);
- cobertura e largura dos intervalos preditivos (CSV);
- um resumo da execução (JSON), com a configuração usada, os intervalos escolhidos e avisos, como a fração do teste fora da faixa observada no treino (a RB discretizada não extrapola);
- o modelo treinado, lido de volta pelo painel.

## Estrutura do repositório

```
rbquant/          biblioteca
  dados.py        leitura, divisão por origem móvel, discretização ajustada no treino
  estrutura.py    aprendizado da estrutura
  quantizacao.py  armazenamento das CPTs em float64/float32/float16/uint8
  inferencia.py   motor de inferência, inclusive em aritmética inteira
  metricas.py     métricas de erro, intervalos e testes estatísticos
  pipeline.py     protocolo de avaliação
  graficos.py     gráficos usados pelo painel e pelo relatório (Altair)
  relatorio.py    relatório HTML autocontido
  __main__.py     linha de comando (novo, verificar, rodar, relatorio, painel)
app/              painel web local (Streamlit)
configs/          configurações YAML das bases
exemplos/         bases de exemplo e suas fontes
testes/           testes automatizados do motor e do painel
docs/             imagens do README e relatórios de exemplo publicados no GitHub Pages
```

## Testes

```bash
python testes/test_motor.py
python testes/test_painel.py
```

Os testes rodam no GitHub Actions a cada envio. Na base pública da turbina, eles verificam que:

- as posteriores em `float64` coincidem com as do pgmpy (diferença inferior a 10⁻¹² com evidência completa e a 10⁻¹⁰ com entradas ausentes, nas amostras cuja evidência tem probabilidade não nula);
- a inferência inteira escolhe o mesmo intervalo mais provável que a `float64` em mais de 99,8% das amostras de cada padrão de ausência, excluídos os quase-empates e as amostras sem suporte após o arredondamento para 8 bits (ver Limitações);
- os tamanhos das tabelas seguem as razões esperadas entre formatos (2, 4 e 8 vezes);
- não há transbordamento nos acumuladores inteiros;
- todas as páginas do painel abrem sem erro, em português e em inglês.

## Reprodutibilidade

O *hill climbing* do pgmpy depende da ordem de iteração de conjuntos em Python. Para obter o mesmo grafo em execuções diferentes, o `rbquant` fixa `PYTHONHASHSEED=0` (a linha de comando e os testes se reiniciam com ela). Ao usar a biblioteca em scripts próprios, defina a variável antes:

```bash
# Windows
set PYTHONHASHSEED=0
# Linux/macOS
export PYTHONHASHSEED=0
```

## Limitações

- A indisponibilidade de cada entrada precisa ser conhecida no momento da consulta; a detecção de falhas não faz parte do protocolo.
- As ausências são simuladas pela remoção de colunas, e não por falhas físicas como valores congelados ou ruído.
- No formato `uint8`, probabilidades menores que 1/510 são arredondadas para zero. Com algumas entradas ausentes, poucas amostras podem ficar com pontuação zero em todos os intervalos; nesse caso a ferramenta devolve a posterior uniforme. Na base da turbina, isso afetou de 3,3% a 3,5% das amostras de teste quando a entrada AT estava ausente.
- A discretização limita a resolução das estimativas e impede a extrapolação.
- A inferência exata pode ficar custosa em grafos com grande largura de árvore.

## Dependências principais

pgmpy 0.1.25, NumPy, pandas, scikit-learn, SciPy, statsmodels, NetworkX, Matplotlib e Streamlit. As versões estão em `requirements.txt`.

## Como citar

Se usar o rbquant, cite o software (o botão **Cite this repository** no GitHub fornece APA e BibTeX):

> Rodrigues, V. O. (2026). *rbquant: reproducible evaluation of soft sensors based on quantized discrete Bayesian networks under missing inputs* (Versão 1.6.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.25064823

O DOI [10.5281/zenodo.25064822](https://doi.org/10.5281/zenodo.25064822) aponta sempre para a versão mais recente.

## Licença

[MIT](LICENSE) © 2026 Valéria Oliveira Rodrigues
