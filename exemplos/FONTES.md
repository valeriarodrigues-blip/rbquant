# Bases de exemplo

## planta_sintetica.csv
Dados inventados (gerados por programa), no formato de planilha brasileira
(`;` como separador e vírgula decimal). Servem só para testar o rbquant.

## turbina_gas_uci.csv
Dados reais e públicos: **Gas Turbine CO and NOx Emission Data Set**, UCI
Machine Learning Repository, 2019. DOI: https://doi.org/10.24432/C5WC95 ·
licença CC BY 4.0 (pode usar e redistribuir citando a fonte).

- Turbina a gás no noroeste da Turquia, de 01/01/2011 a 31/12/2015.
- 36.733 linhas, uma por hora (média da hora), em ordem cronológica.
- Os cinco arquivos anuais originais (gt_2011.csv a gt_2015.csv) foram
  juntados nesta ordem, sem nenhuma outra alteração.
- Entradas: AT temperatura ambiente (°C), AP pressão ambiente (mbar),
  AH umidade (%), AFDP diferença de pressão no filtro de ar (mbar),
  GTEP pressão de exaustão (mbar), TIT temperatura de entrada da turbina (°C),
  TAT temperatura após a turbina (°C), TEY energia gerada (MWh),
  CDP pressão de descarga do compressor (mbar).
- Saídas medidas pelo analisador: CO e NOX (mg/m³).

Artigo que apresentou a base: Kaya, H.; Tüfekci, P.; Uzun, E. (2019).
Predicting CO and NOx emissions from gas turbines: novel data and a benchmark
PEMS. Turkish Journal of Electrical Engineering & Computer Sciences, 27,
4783–4796.

## qualidade_ar_uci.csv
Dados reais e públicos: **Air Quality Data Set**, UCI Machine Learning
Repository, 2016. DOI: https://doi.org/10.24432/C59K5F · licença CC BY 4.0.

- Multissensor de gás (5 sensores de óxido metálico) numa rua de uma cidade
  italiana, de 10/03/2004 a 04/04/2005, 9.357 linhas, uma por hora.
- Alvo usado: CO(GT), monóxido de carbono medido pelo analisador de
  referência (mg/m³). Entradas: PT08.S1 a PT08.S5, T, RH e AH.
- Alterações em relação ao original: Date e Time viraram uma coluna
  data_hora (AAAA-MM-DD hh:mm:ss); o código -200 (valor ausente) virou célula
  vazia; ficaram só as colunas acima.
- Não usamos o benzeno C6H6(GT) como alvo: nesta base ele é praticamente uma
  função exata do sensor PT08.S2 (um polinômio de grau 3 o reproduz com erro
  médio de 0,03 µg/m³), então não testa um sensor virtual de verdade.

Artigo que apresentou a base: De Vito, S.; Massera, E.; Piga, M.;
Martinotto, L.; Di Francia, G. (2008). On field calibration of an electronic
nose for benzene estimation in an urban pollution monitoring scenario.
Sensors and Actuators B: Chemical, 129(2), 750–757.
