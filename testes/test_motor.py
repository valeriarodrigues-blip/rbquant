"""Testes de correção do motor de inferência contra o pgmpy.

    python -m pytest testes/ -q      (ou: python testes/test_motor.py)

Usa a base pública da turbina a gás (exemplos/turbina_gas_uci.csv, descrita em
configs/turbina_gas_uci.yaml): treino nos primeiros 80 % da série, teste nos 20 % finais,
nove entradas discretizadas em 3 intervalos.
"""
import os
import subprocess
import sys
from itertools import combinations

# O Hill Climbing do pgmpy depende da ordem de hash: sem PYTHONHASHSEED=0 o grafo
# aprendido muda entre execuções. Rodado direto, o teste se reinicia com a semente fixa.
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":
    sys.exit(subprocess.call([sys.executable, *sys.argv], env={**os.environ, "PYTHONHASHSEED": "0"}))

import numpy as np

RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, RAIZ)
from rbquant import dados as D, estrutura as E, inferencia as I, quantizacao as Q  # noqa: E402
from rbquant.config import carregar_config  # noqa: E402
from rbquant.pipeline import carregar_dados  # noqa: E402

_cfg = carregar_config(os.path.join(RAIZ, "configs", "turbina_gas_uci.yaml"))
_df, V, _ = carregar_dados(_cfg)
ALVO = _cfg.alvo
_itr, _ite = D.holdout_temporal(len(_df))
TR, TE, _, _ = D.preparar(_df, _itr, _ite, V, 3, alvo=ALVO)
BN, _ = E.aprender(TR)
N = 200   # amostras comparadas com o pgmpy (uma consulta por amostra, mais lento)


def _pgmpy(presentes):
    return I.inferir_pgmpy(BN, TE.iloc[:N], presentes, ALVO)


def _padroes(ks):
    for k in ks:
        for faltando in combinations(V, k):
            yield faltando, [v for v in V if v not in faltando]


def test_float64_igual_pgmpy_evidencia_completa():
    ev = {v: a[:N] for v, a in I.evidencias(TE, V).items()}
    p = I.MotorInferencia(Q.RedeQuantizada(BN, "float64")).posterior(ev, ALVO)
    assert np.abs(p - _pgmpy(V)).max() < 1e-12


def test_float64_igual_pgmpy_com_ocultas():
    # Evidência com probabilidade zero no modelo (combinação nunca vista no treino):
    # o pgmpy devolve NaN e o rbquant, posterior uniforme. A comparação é feita nas demais.
    for faltando, pres in _padroes((1, 2)):
        ev = {v: a[:N] for v, a in I.evidencias(TE, pres).items()}
        p = I.MotorInferencia(Q.RedeQuantizada(BN, "float64")).posterior(ev, ALVO)
        q = _pgmpy(pres)
        validas = np.isfinite(q).all(axis=1)
        assert validas.mean() > 0.95, (faltando, "muitas evidências com probabilidade zero")
        assert np.abs(p[validas] - q[validas]).max() < 1e-10, faltando


def test_inteiro_concorda_com_float64():
    """Decisão (intervalo mais provável) da aritmética inteira contra a float64.

    Duas fontes de discordância são esperadas e reportadas à parte:
      * sem suporte: após o arredondamento para 8 bits, probabilidades < 1/510 viram 0
        e algumas amostras ficam com pontuação zero em todos os intervalos;
      * quase-empate: os dois intervalos mais prováveis diferem em menos de 0,01 na float64.
    Nas demais amostras, a decisão deve coincidir em mais de 99,8 % em cada padrão de ausência
    (na base da turbina, o menor valor observado é 99,87 %, com TEY ausente).
    """
    f64 = I.MotorInferencia(Q.RedeQuantizada(BN, "float64"))
    i8 = I.MotorInferencia(Q.RedeQuantizada(BN, "uint8"), "int")
    linhas = []
    for faltando, pres in _padroes((0, 1, 2)):
        ev = I.evidencias(TE, pres)
        pf = f64.posterior(ev, ALVO)
        a, za = f64.prever(ev, ALVO)
        b, zb = i8.prever(ev, ALVO)
        s = np.sort(pf, axis=1)
        comparaveis = ~za & ~zb & ((s[:, -1] - s[:, -2]) > 0.01)
        linhas.append(("+".join(faltando) or "nenhuma", float((a == b).mean()), float(zb.mean()),
                       float((a == b)[comparaveis].mean())))
    linhas.sort(key=lambda x: x[1])
    for nome, total, sem, comp in linhas[:3]:
        print(f"   ausentes {nome}: concordância {total:.2%} (sem suporte em uint8: {sem:.2%}; "
              f"demais amostras: {comp:.2%})")
    pior = min(linhas, key=lambda x: x[3])
    print(f"   menor concordância nas demais amostras: {pior[3]:.2%} (ausentes {pior[0]})")
    assert pior[3] > 0.998, pior


def test_memoria_real():
    b = {t: Q.RedeQuantizada(BN, t).nbytes for t in Q.TIPOS}
    assert b["float32"] * 2 == b["float64"] and b["float16"] * 4 == b["float64"]
    assert b["uint8"] * 8 == b["float64"]
    assert Q.RedeQuantizada(BN, "float16").tabelas[ALVO].dados.dtype == np.float16


def test_sem_overflow_inteiro():
    ev = I.evidencias(TE, V[:2])  # demais entradas ocultas
    s = I.MotorInferencia(Q.RedeQuantizada(BN, "uint8"), "int").pontuacoes(ev, ALVO)
    assert s.dtype == np.int32 and s.min() >= 0


if __name__ == "__main__":
    falhou = False
    for nome, fn in list(globals().items()):
        if nome.startswith("test_"):
            try:
                fn()
                print("ok  ", nome)
            except AssertionError as e:
                falhou = True
                print("ERRO", nome, e)
    sys.exit(1 if falhou else 0)
