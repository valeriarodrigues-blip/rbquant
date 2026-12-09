"""Armazenamento REAL das CPTs em cada representação numérica.

Cada tabela fica guardada de fato no tipo declarado (e não convertida de volta
para float64), e ``nbytes`` devolve o tamanho efetivo em memória.

Representações:
    float64  referência (sem compressão)
    float32  IEEE 754 precisão simples
    float16  IEEE 754 meia precisão
    uint8    inteiro de 8 bits sem sinal, escala fixa: v = round(p * 255)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TIPOS = ["float64", "float32", "float16", "uint8"]
ESCALA_UINT8 = 255


@dataclass
class TabelaQuantizada:
    variavel: str
    escopo: list[str]          # [variável, pai_1, pai_2, ...] (ordem do pgmpy)
    cards: tuple[int, ...]
    tipo: str
    dados: np.ndarray          # armazenado no tipo real

    @property
    def nbytes(self) -> int:
        return int(self.dados.nbytes)

    def desquantizar(self) -> np.ndarray:
        """Volta para float64 e renormaliza cada coluna (soma = 1)."""
        v = self.dados.astype(np.float64)
        if self.tipo == "uint8":
            v = v / ESCALA_UINT8
        s = v.sum(axis=0, keepdims=True)
        return v / np.where(s == 0, 1.0, s)

    def colunas_zeradas(self) -> int:
        """Configurações de pais cujas probabilidades viraram todas zero."""
        s = self.dados.astype(np.float64).sum(axis=0)
        return int((s == 0).sum())


def quantizar_valores(p: np.ndarray, tipo: str) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if tipo == "float64":
        return p.copy()
    if tipo == "float32":
        return p.astype(np.float32)
    if tipo == "float16":
        return p.astype(np.float16)
    if tipo == "uint8":
        return np.clip(np.rint(p * ESCALA_UINT8), 0, ESCALA_UINT8).astype(np.uint8)
    raise ValueError(f"tipo desconhecido: {tipo}")


class RedeQuantizada:
    """Rede Bayesiana com CPTs guardadas em um único tipo numérico."""

    def __init__(self, bn_pgmpy, tipo: str):
        self.tipo = tipo
        self.arestas = list(bn_pgmpy.edges())
        self.nos = list(bn_pgmpy.nodes())
        self.tabelas: dict[str, TabelaQuantizada] = {}
        for cpd in bn_pgmpy.cpds:
            valores = np.asarray(cpd.values, dtype=np.float64)
            self.tabelas[cpd.variable] = TabelaQuantizada(
                variavel=cpd.variable,
                escopo=list(cpd.variables),
                cards=tuple(int(c) for c in cpd.cardinality),
                tipo=tipo,
                dados=quantizar_valores(valores, tipo),
            )

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in self.tabelas.values())

    @property
    def n_parametros(self) -> int:
        return sum(t.dados.size for t in self.tabelas.values())

    def colunas_zeradas(self) -> int:
        return sum(t.colunas_zeradas() for t in self.tabelas.values())

    def erro_quantizacao(self, ref: "RedeQuantizada") -> float:
        """Maior erro absoluto entre as probabilidades desquantizadas e a referência."""
        return max(float(np.abs(self.tabelas[v].desquantizar()
                                - ref.tabelas[v].desquantizar()).max())
                   for v in self.tabelas)

    def para_pgmpy(self):
        """Rede pgmpy float64 reconstruída a partir das tabelas desquantizadas
        (útil para comparar com a inferência do pgmpy)."""
        from pgmpy.factors.discrete import TabularCPD
        from pgmpy.models import BayesianNetwork

        bn = BayesianNetwork(self.arestas)
        bn.add_nodes_from(self.nos)
        cpds = []
        for t in self.tabelas.values():
            v = t.desquantizar()
            pais = t.escopo[1:]
            cpds.append(TabularCPD(
                t.variavel, t.cards[0], v.reshape(t.cards[0], -1),
                evidence=pais or None,
                evidence_card=list(t.cards[1:]) or None,
                state_names={var: list(range(c)) for var, c in zip(t.escopo, t.cards)},
            ))
        bn.add_cpds(*cpds)
        return bn
