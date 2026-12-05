"""rbquant — Quantização de CPTs de Redes Bayesianas para sensores virtuais.

Módulos:
    dados        carregamento, divisão temporal e discretização sem vazamento
    estrutura    aprendizado de estrutura (Hill Climbing + BIC e alternativas)
    quantizacao  armazenamento real das CPTs em float64/float32/float16/uint8
    inferencia   motor de inferência vetorizado, com aritmética nativa por tipo
    metricas     métricas de classificação/regressão e testes estatísticos
"""
__version__ = "2.0.0"
