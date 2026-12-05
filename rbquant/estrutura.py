"""Aprendizado de estrutura e parâmetros.

* ``aprender``: Hill Climbing (pontuação BIC, K2 ou BDeu), registrando o BIC
  final, o número de arestas/parâmetros, o tempo e em quantas iterações a busca
  realmente convergiu.
* ``aprender_alternativo``: PC, Árvore de Chow-Liu, TAN e Naive Bayes, para
  comparar com o Hill Climbing.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from pgmpy.estimators import (BDeuScore, BicScore, HillClimbSearch, K2Score,
                              MaximumLikelihoodEstimator, PC, TreeSearch)
from pgmpy.models import BayesianNetwork

PONTUACOES = {"bic": BicScore, "k2": K2Score, "bdeu": BDeuScore}


def ajustar_parametros(arestas, dados: pd.DataFrame, nos=None):
    bn = BayesianNetwork(list(arestas))
    bn.add_nodes_from(nos or list(dados.columns))
    bn.fit(dados, estimator=MaximumLikelihoodEstimator,
           state_names={c: list(range(int(dados[c].max()) + 1)) for c in dados.columns})
    return bn


def pontuacao_bic(bn, dados) -> float:
    return float(BicScore(dados).score(bn))


def n_parametros_livres(bn) -> int:
    """Soma, sobre os nós, de (k-1) * prod(k_pais)."""
    tot = 0
    for cpd in bn.cpds:
        k = int(cpd.cardinality[0])
        tot += (k - 1) * int(np.prod(cpd.cardinality[1:])) if len(cpd.cardinality) > 1 else k - 1
    return tot


def iteracoes_ate_convergir(dados, pontuacao="bic", max_indegree=3, limite=500):
    """Menor max_iter que já produz a mesma estrutura que ``limite`` iterações."""
    hc = HillClimbSearch(dados)
    sc = PONTUACOES[pontuacao](dados)
    alvo = set(hc.estimate(scoring_method=sc, max_indegree=max_indegree,
                           max_iter=limite, show_progress=False).edges())
    for it in range(1, limite + 1):
        e = set(hc.estimate(scoring_method=sc, max_indegree=max_indegree,
                            max_iter=it, show_progress=False).edges())
        if e == alvo:
            return it
    return limite


def aprender(dados: pd.DataFrame, pontuacao="bic", max_indegree=3, max_iter=500):
    t0 = time.perf_counter()
    dag = HillClimbSearch(dados).estimate(
        scoring_method=PONTUACOES[pontuacao](dados),
        max_indegree=max_indegree, max_iter=max_iter, show_progress=False)
    t_estrutura = time.perf_counter() - t0
    t0 = time.perf_counter()
    bn = ajustar_parametros(dag.edges(), dados)
    t_param = time.perf_counter() - t0
    return bn, {
        "algoritmo": f"HC-{pontuacao.upper()}",
        "max_indegree": max_indegree,
        "arestas": len(bn.edges()),
        "parametros_livres": n_parametros_livres(bn),
        "bic": pontuacao_bic(bn, dados),
        "t_estrutura_s": t_estrutura,
        "t_parametros_s": t_param,
    }


def _sem_ciclos(arestas):
    """O PC do pgmpy 0.1.25 às vezes orienta o PDAG com ciclos; descarta a
    aresta que fecharia o ciclo (ordem estável)."""
    import networkx as nx
    g = nx.DiGraph()
    ok = []
    for u, v in sorted(arestas):
        g.add_edge(u, v)
        if nx.is_directed_acyclic_graph(g):
            ok.append((u, v))
        else:
            g.remove_edge(u, v)
    return ok


def aprender_alternativo(dados: pd.DataFrame, algoritmo: str, alvo: str):
    t0 = time.perf_counter()
    if algoritmo == "PC":
        dag = PC(dados).estimate(ci_test="chi_square", significance_level=0.01,
                                 show_progress=False)
        arestas = _sem_ciclos(dag.edges())
    elif algoritmo == "Chow-Liu":
        arestas = list(TreeSearch(dados).estimate(estimator_type="chow-liu",
                                                  show_progress=False).edges())
    elif algoritmo == "TAN":
        arestas = list(TreeSearch(dados).estimate(estimator_type="tan", class_node=alvo,
                                                  show_progress=False).edges())
    elif algoritmo == "Naive Bayes":
        arestas = [(alvo, v) for v in dados.columns if v != alvo]
    else:
        raise ValueError(algoritmo)
    t_estrutura = time.perf_counter() - t0
    bn = ajustar_parametros(arestas, dados)
    return bn, {
        "algoritmo": algoritmo,
        "max_indegree": max((len(bn.get_parents(n)) for n in bn.nodes()), default=0),
        "arestas": len(bn.edges()),
        "parametros_livres": n_parametros_livres(bn),
        "bic": pontuacao_bic(bn, dados),
        "t_estrutura_s": t_estrutura,
        "t_parametros_s": np.nan,
    }
