"""Métricas de desempenho e testes estatísticos."""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, f1_score


def classificacao(y_true, y_pred) -> dict:
    return {
        "acuracia": float(np.mean(y_true == y_pred)),
        "acuracia_balanceada": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
    }


def regressao(y_cont, y_est) -> dict:
    """MAE, RMSE (na unidade do alvo), MAPE (%) e R² sobre o valor contínuo do alvo."""
    e = y_est - y_cont
    ss_res = float(np.sum(e ** 2))
    ss_tot = float(np.sum((y_cont - y_cont.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "mape": float(np.mean(np.abs(e) / np.abs(y_cont)) * 100),
        "r2": 1 - ss_res / ss_tot,
    }


def estimativa_continua(posterior, medias_bins):
    """Valor esperado do alvo sob a posterior: sum_k P(k|e) * média_treino(k)."""
    return posterior @ np.asarray(medias_bins)


def mcnemar(acerto_a, acerto_b) -> dict:
    """Teste de McNemar exato (binomial) para acertos pareados de dois modelos."""
    b = int(np.sum(acerto_a & ~acerto_b))
    c = int(np.sum(~acerto_a & acerto_b))
    p = 1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue)
    return {"so_a_acerta": b, "so_b_acerta": c, "p_valor": p}


def concordancia(pred_a, pred_b) -> float:
    """Fração de amostras com a mesma classe prevista (Limitação e)."""
    return float(np.mean(pred_a == pred_b))


def ic_bootstrap(valores, n=2000, alfa=0.05, seed=0):
    """IC percentil da média (para métricas por amostra, ex.: acerto 0/1)."""
    rng = np.random.default_rng(seed)
    v = np.asarray(valores, dtype=float)
    medias = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    return float(np.quantile(medias, alfa / 2)), float(np.quantile(medias, 1 - alfa / 2))


def friedman(*grupos) -> dict:
    """Friedman para medidas repetidas (ex.: tempo por tipo em cada repetição)."""
    s, p = stats.friedmanchisquare(*grupos)
    return {"estatistica": float(s), "p_valor": float(p)}


def wilcoxon(a, b) -> dict:
    s, p = stats.wilcoxon(a, b)
    return {"estatistica": float(s), "p_valor": float(p)}


def quantil_posterior(posterior, bordas, p):
    """Quantil p da posterior discreta do alvo, tratada como mistura de uniformes,
    uma por bin (bordas do treino), com interpolação linear dentro do bin."""
    post = np.atleast_2d(np.asarray(posterior, dtype=float))
    bordas = np.asarray(bordas, dtype=float)
    cdf = np.cumsum(post, axis=1)
    cdf = np.clip(cdf / cdf[:, -1:], 0, 1)
    k = np.minimum((cdf < p).sum(axis=1), post.shape[1] - 1)
    antes = np.where(k > 0, np.take_along_axis(cdf, np.maximum(k - 1, 0)[:, None], 1)[:, 0], 0.0)
    massa = np.take_along_axis(post / post.sum(1, keepdims=True), k[:, None], 1)[:, 0]
    frac = np.where(massa > 0, (p - antes) / np.where(massa > 0, massa, 1), 0.5)
    return bordas[k] + np.clip(frac, 0, 1) * (bordas[k + 1] - bordas[k])


def intervalo_preditivo(posterior, bordas, alfa=0.10):
    """Intervalo central (1-alfa) da posterior discreta do alvo: quantis alfa/2 e 1-alfa/2."""
    return quantil_posterior(posterior, bordas, alfa / 2), quantil_posterior(posterior, bordas, 1 - alfa / 2)


def calibracao(posterior, bordas, y, niveis=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95)) -> list[dict]:
    """Cobertura observada do intervalo central para cada nível nominal."""
    y = np.asarray(y, dtype=float)
    saida = []
    for n in niveis:
        lo, hi = intervalo_preditivo(posterior, bordas, 1 - n)
        saida.append({"nominal": float(n), "observada": float(np.mean((y >= lo) & (y <= hi))),
                      "largura": float(np.mean(hi - lo))})
    return saida
