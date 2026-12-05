"""Carregamento, divisão temporal e discretização sem vazamento de informação.

  * a divisão treino/teste respeita a ordem temporal;
  * o discretizador é ajustado SOMENTE no treino e aplicado ao teste;
  * cada bin do alvo guarda o valor médio do alvo no treino, o que permite
    avaliar a rede também como regressor (MAE, RMSE, MAPE).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer

ALVO = "y"   # nome padrão da coluna-alvo; o pipeline usa o alvo do YAML


def carregar(caminho: str) -> pd.DataFrame:
    df = pd.read_csv(caminho)
    if df.isnull().any().any():
        raise ValueError("A base contém valores ausentes.")
    return df.reset_index(drop=True)


# ── Divisões ────────────────────────────────────────────────────────────────

def holdout_temporal(n: int, frac_teste: float = 0.2, gap: int = 0):
    """Primeiros (1-frac) para treino, últimos frac para teste.

    ``gap`` descarta amostras entre treino e teste para evitar que janelas
    deslizantes (médias e desvios móveis, atrasos) cruzem a fronteira.
    """
    corte = int(n * (1 - frac_teste))
    return np.arange(0, corte), np.arange(corte + gap, n)


def rolling_origin(n: int, k: int = 5, frac_treino_inicial: float = 0.5, gap: int = 10):
    """Validação por origem móvel (janela de treino expansiva).

    Divide o trecho após o treino inicial em ``k`` blocos consecutivos de teste.
    Dobra i: treina em [0, início_i - gap) e testa no bloco i.
    """
    inicio = int(n * frac_treino_inicial)
    limites = np.linspace(inicio, n, k + 1).astype(int)
    dobras = []
    for i in range(k):
        a, b = limites[i], limites[i + 1]
        dobras.append((np.arange(0, a - gap), np.arange(a, b)))
    return dobras


def aleatoria(n: int, frac_teste: float = 0.2, seed: int = 42):
    """Divisão aleatória — só para comparação; não use em séries temporais."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    corte = int(n * (1 - frac_teste))
    return np.sort(idx[:corte]), np.sort(idx[corte:])


# ── Discretização ───────────────────────────────────────────────────────────

@dataclass
class Discretizacao:
    variaveis: list[str]
    n_bins: int
    estrategia: str = "quantile"
    n_bins_alvo: int | None = None              # None = mesmo número das entradas
    alvo: str = ALVO                            # nome da coluna-alvo
    disc: KBinsDiscretizer | None = None
    medias_alvo: np.ndarray | None = None       # valor representativo de cada bin do alvo
    bordas: dict = field(default_factory=dict)

    def ajustar(self, df_treino: pd.DataFrame) -> "Discretizacao":
        cols = self.variaveis + [self.alvo]
        kw = {}
        if self.estrategia == "quantile" and "quantile_method" in KBinsDiscretizer().get_params():
            kw["quantile_method"] = "linear"   # comportamento clássico do sklearn < 1.7
        nb = [self.n_bins] * len(self.variaveis) + [self.n_bins_alvo or self.n_bins]
        self.disc = KBinsDiscretizer(n_bins=nb, encode="ordinal",
                                     strategy=self.estrategia, **kw)
        self.disc.fit(df_treino[cols])
        self.bordas = {c: self.disc.bin_edges_[i] for i, c in enumerate(cols)}
        y_bin = self.transformar(df_treino)[self.alvo].values
        y = df_treino[self.alvo].values
        bordas = self.bordas[self.alvo]
        # bin vazio (raro): usa o ponto médio das bordas em vez de NaN
        self.medias_alvo = np.array([y[y_bin == b].mean() if np.any(y_bin == b)
                                     else (bordas[b] + bordas[b + 1]) / 2
                                     for b in range(self.cardinalidade(self.alvo))])
        return self

    def transformar(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = self.variaveis + [self.alvo]
        x = self.disc.transform(df[cols]).astype(np.int64)
        return pd.DataFrame(x, columns=cols, index=df.index)

    def cardinalidade(self, var: str) -> int:
        # sklearn remove bordas repetidas (ex.: variável com muitos zeros)
        return len(self.bordas[var]) - 1


def preparar(df: pd.DataFrame, idx_treino, idx_teste, variaveis, n_bins, n_bins_alvo=None,
             alvo: str = ALVO):
    """Retorna (treino_disc, teste_disc, y_teste_continuo, discretizacao)."""
    d = Discretizacao(list(variaveis), n_bins, n_bins_alvo=n_bins_alvo, alvo=alvo).ajustar(df.iloc[idx_treino])
    return (d.transformar(df.iloc[idx_treino]), d.transformar(df.iloc[idx_teste]),
            df[alvo].values[idx_teste], d)
