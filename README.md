# rbquant

[![tests](https://github.com/valeriarodrigues-blip/rbquant/actions/workflows/testes.yml/badge.svg)](https://github.com/valeriarodrigues-blip/rbquant/actions/workflows/testes.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![DOI](https://zenodo.org/badge/github/1485075569.svg)](https://doi.org/10.5281/zenodo.25064822)

**Reproducible evaluation of soft sensors based on quantized discrete Bayesian networks under missing inputs.**

[Leia em português](README.pt.md)

`rbquant` takes a time series stored as CSV and a YAML configuration file and runs a complete evaluation protocol for soft sensors built on discrete Bayesian networks (BNs). It is aimed at process engineers and researchers: after installation, the whole workflow runs from the command line or from a local web dashboard, with no programming required.

![Temporal replay in the dashboard: gas turbine test data with the AT input switched off](docs/painel.png)

*Temporal replay of the gas turbine test data (public UCI dataset) with the AT input switched off in the shaded period. The 8-bit network keeps its estimate stable, while linear regression with mean imputation drifts.*

## Features

- **Temporal validation without information leakage.** Rolling-origin evaluation: each fold trains only on data preceding its test block, with a configurable gap at the boundary. Discretization, bin selection and learning use training data only.
- **Automatic discretization choice.** The number of bins for inputs and target is chosen by inner validation (first 80% of the training data to fit, last 20% to evaluate), never using the test set.
- **Network learning.** Structure by hill climbing with the BIC score and a limit on parents per node; conditional probability tables (CPTs) by maximum likelihood.
- **Reduced-precision CPTs.** Tables are actually stored as `float64`, `float32`, `float16` or 8-bit unsigned integers (`uint8`), and the reported size is the memory they really occupy.
- **Own inference engine.** Exact, vectorized inference in each table format; for `uint8`, posterior scores are computed with integer arithmetic, without overflow.
- **Systematic simulation of missing inputs.** Every combination of up to *m* missing inputs is evaluated. The BN marginalizes the missing inputs; baselines use mean imputation; a bank of linear regressions (one model per input subset) serves as a reference.
- **Baselines.** Linear regression, random forest and MLP (scikit-learn), evaluated under the same protocol.
- **Metrics and uncertainty.** MAE, RMSE, MAPE, R², CPT size, differences between formats, and coverage and width of 90% predictive intervals. Statistical comparison with the Wilcoxon signed-rank test paired by scenario.
- **Local bilingual dashboard (EN/PT).** Numbered workflow (data → train and evaluate → sensor dropouts → real time). Charts of error per model, model size vs. error, error per temporal fold, interval calibration, the weight of each input and a heatmap of pairs of missing inputs. The network graph highlights the target's Markov blanket and greys out sensors that are switched off. The real-time replay shows 50% and 90% interval bands, a quantile dot plot of the current estimate and a status badge (OK / Caution / No support).
- **HTML report.** `python -m rbquant relatorio` writes a single self-contained page with the aggregated results (no raw data), which opens in any browser. The dashboard has a download button for the same report. [See example reports](https://valeriarodrigues-blip.github.io/rbquant/).
- **Reproducibility.** Configuration recorded in YAML, fixed seeds, results saved as CSV and JSON.

## Installation

Requires Python 3.11 or later (tested with 3.13).

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

The first installation downloads about 1 GB, because pgmpy depends on PyTorch.

## Quick start

```bash
# 1. Create a configuration from a CSV (detects separator, decimal mark and date/time column)
python -m rbquant novo data.csv --alvo y

# 2. Check data and configuration
python -m rbquant verificar configs/my_dataset.yaml

# 3. Run the full protocol (add --rapido for a quick single 80/20 split)
python -m rbquant rodar configs/my_dataset.yaml

# 4. Open the dashboard in the browser
python -m rbquant painel

# 5. (optional) Save an HTML report of the results (--idioma en for English)
python -m rbquant relatorio configs/my_dataset.yaml
```

The dashboard runs on the local machine only: the server accepts connections from the same computer and no data is sent to the internet, so it can be used with confidential industrial data.

## Configuration

Each dataset is described by a YAML file. Only `nome` (name), `dados` (CSV path) and `alvo` (target column) are required; the other fields have defaults. See `configs/exemplo_comentado.yaml` for every option.

```yaml
nome: turbina_gas_uci
dados: ../exemplos/turbina_gas_uci.csv
alvo: NOX
entradas: [AT, AP, AH, AFDP, GTEP, TIT, TAT, TEY, CDP]
gerar: {}                         # derived features, e.g. atrasos: {current: [1, 2]}
validacao: {dobras: 5, frac_treino_inicial: 0.5, intervalo: 10}
bins_entrada: [3, 5, 8, 10, 12]   # list: chosen by inner validation
bins_alvo: [3, 5, 8, 12, 16]
tipos: [float64, float32, float16, uint8]   # uint8 tables use integer inference
falhas_max: 2                     # scenarios with 1 or 2 missing inputs
linhas_de_base: [regressao_linear, floresta, mlp]
```

Derived features declared in `gerar` (lags, rolling means and standard deviations) are computed from past values only.

## Examples with public data

The `exemplos/` folder contains a synthetic plant and two public datasets from the UCI Machine Learning Repository, with their configurations in `configs/`. Sources and licenses are listed in `exemplos/FONTES.md`.

| Dataset | Records | Inputs | Target |
|---|---|---|---|
| Synthetic plant (made-up data) | – | motor current and pressure, `;` separator, comma decimal, a text column | flow rate, 20 s dead time |
| Gas Turbine CO and NOx Emission | 36,733 | 9 ambient and process variables | NOx |
| Air Quality | 7,344 (after removing missing values) | 5 metal-oxide sensors, temperature and humidity | CO (reference analyzer) |

```bash
python -m rbquant rodar configs/turbina_gas_uci.yaml
python -m rbquant rodar configs/qualidade_ar_uci.yaml
```

With the default configuration, the full protocol takes about 1 minute on the air quality dataset and 4 minutes on the gas turbine dataset, depending on the computer.

## Outputs

Each run writes to the dataset's results folder (`resultados_<name>/`):

- metrics per fold, model and numeric format (CSV);
- metrics per missing-input scenario (CSV);
- coverage and width of predictive intervals (CSV);
- a run summary (JSON) with the configuration used, the selected bins and warnings, such as the fraction of test data outside the training range (a discretized BN does not extrapolate);
- the trained model, read back by the dashboard.

## Repository structure

```
rbquant/          library
  dados.py        loading, rolling-origin split, discretization fitted on training data
  estrutura.py    structure learning
  quantizacao.py  CPT storage in float64/float32/float16/uint8
  inferencia.py   inference engine, including integer arithmetic
  metricas.py     error metrics, intervals and statistical tests
  pipeline.py     evaluation protocol
  graficos.py     charts shared by the dashboard and the report (Altair)
  relatorio.py    self-contained HTML report
  __main__.py     command line (novo, verificar, rodar, relatorio, painel)
app/              local web dashboard (Streamlit)
configs/          YAML configurations
exemplos/         example datasets and their sources
testes/           automated tests of the engine and the dashboard
docs/             README images and the example reports published on GitHub Pages
```

## Tests

```bash
python testes/test_motor.py
python testes/test_painel.py
```

The tests run on GitHub Actions at every push. On the public gas turbine dataset they check that:

- `float64` posteriors match pgmpy's (difference below 10⁻¹² with full evidence and below 10⁻¹⁰ with missing inputs, for samples whose evidence has non-zero probability);
- integer inference picks the same most likely bin as `float64` in more than 99.8% of the samples of every missing-input pattern, excluding near-ties and samples left without support by 8-bit rounding (see Limitations);
- table sizes follow the expected ratios between formats (2, 4 and 8 times);
- integer accumulators do not overflow;
- every dashboard page opens without errors, in Portuguese and in English.

## Reproducibility

pgmpy's hill climbing depends on Python's set iteration order. To obtain the same graph across runs, `rbquant` sets `PYTHONHASHSEED=0` (the command line and the tests restart themselves with it). When calling the library from your own scripts, set it beforehand:

```bash
# Windows
set PYTHONHASHSEED=0
# Linux/macOS
export PYTHONHASHSEED=0
```

## Limitations

- The unavailability of each input must be known at query time; fault detection is not part of the protocol.
- Missing inputs are simulated by removing columns, not by physical faults such as frozen values or noise.
- In the `uint8` format, probabilities below 1/510 are rounded to zero. With some inputs missing, a few samples may get zero score in every bin; the tool then returns a uniform posterior. On the gas turbine dataset this affected 3.3% to 3.5% of the test samples when the AT input was missing.
- Discretization limits the resolution of the estimates and prevents extrapolation.
- Exact inference can become expensive for graphs with large treewidth.

## Main dependencies

pgmpy 0.1.25, NumPy, pandas, scikit-learn, SciPy, statsmodels, NetworkX, Matplotlib and Streamlit. Versions are listed in `requirements.txt`.

## How to cite

If you use rbquant, please cite the software (the **Cite this repository** button on GitHub gives APA and BibTeX):

> Rodrigues, V. O. (2026). *rbquant: reproducible evaluation of soft sensors based on quantized discrete Bayesian networks under missing inputs* (Version 1.6.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25064823

The DOI [10.5281/zenodo.25064822](https://doi.org/10.5281/zenodo.25064822) always points to the latest version.

## License

[MIT](LICENSE) © 2026 Valéria Oliveira Rodrigues
