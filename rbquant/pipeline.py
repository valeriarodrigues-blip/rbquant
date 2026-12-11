"""Pipeline genérico: de um CSV qualquer (descrito por um YAML) até os resultados.

Etapas, para qualquer base:

  1. lê e prepara os dados (``carregar_dados``);
  2. validação temporal por origem móvel;
  3. em cada dobra, escolhe os bins por validação interna (sem olhar o teste);
  4. aprende a rede, avalia float64/float32/float16/uint8 e as linhas de base;
  5. queda de 1..N entradas (RB marginaliza; RL com imputação; banco de RLs);
  6. intervalos preditivos de 90 %.

"""
from __future__ import annotations

import json
import os
import pickle
import time
from dataclasses import dataclass, field
from itertools import combinations
from typing import Callable

import numpy as np
import pandas as pd

from . import dados as D
from . import estrutura as E
from . import inferencia as I
from . import metricas as M
from . import quantizacao as Q
from .config import Config

ARITMETICA = {"float64": "float64", "float32": "float32", "float16": "float16", "uint8": "int"}
NOMES_BASE = {"regressao_linear": "Regressão linear", "floresta": "Floresta aleatória", "mlp": "MLP (64-32)"}


# ── 1. Dados ────────────────────────────────────────────────────────────────

def ler_csv(cfg: Config) -> pd.DataFrame:
    caminho = cfg.caminho_dados
    if not os.path.exists(caminho):
        raise FileNotFoundError(f"Arquivo de dados não encontrado: {caminho}")
    return pd.read_csv(caminho, sep=cfg.separador, decimal=cfg.decimal)


def ler_tempo(s: pd.Series) -> pd.Series:
    """Converte uma coluna de data/hora, aceitando ISO (2004-03-10 18:00) e o formato
    brasileiro (10/03/2004 18:00). Testa as duas leituras e fica com a que reconhece mais
    linhas; no empate, com a que deixa a série em ordem."""
    texto = s.astype(str).str.strip()
    # com barra (10/03/2004) o padrão brasileiro vem primeiro; ISO (2004-03-10) vem primeiro nos demais
    ordem = (True, False) if texto.str.contains("/", regex=False).mean() > 0.5 else (False, True)
    melhores = []
    for dia_primeiro in ordem:
        try:
            t = pd.to_datetime(texto, errors="coerce", dayfirst=dia_primeiro, format="mixed")
        except (ValueError, TypeError):
            t = pd.to_datetime(texto, errors="coerce", dayfirst=dia_primeiro)
        ok = t.notna().mean()
        ordenada = t.dropna().is_monotonic_increasing
        melhores.append((ok, ordenada, t))
    melhores.sort(key=lambda x: (x[0], x[1]), reverse=True)  # sort estável: empate mantém a ordem acima
    return melhores[0][2]


def eh_tempo(s: pd.Series, limite=0.9) -> bool:
    return not pd.api.types.is_numeric_dtype(s) and ler_tempo(s).notna().mean() > limite


def carregar_dados(cfg: Config, df: pd.DataFrame | None = None):
    """Devolve (df_pronto, entradas, relatorio). ``df`` permite passar uma base já lida."""
    df = (ler_csv(cfg) if df is None else df).copy()
    df.columns = [str(c).strip() for c in df.columns]
    rel = {"linhas_lidas": len(df), "colunas_lidas": list(df.columns)}

    if cfg.coluna_tempo:
        if cfg.coluna_tempo not in df:
            raise ValueError(f"coluna_tempo '{cfg.coluna_tempo}' não existe no CSV.")
        t = ler_tempo(df[cfg.coluna_tempo])
        chave = t if t.notna().mean() > 0.9 else pd.to_numeric(df[cfg.coluna_tempo], errors="coerce")
        df = df.assign(_t=chave).sort_values("_t", kind="stable").drop(columns=["_t", cfg.coluna_tempo])

    if cfg.alvo not in df:
        raise ValueError(f"O alvo '{cfg.alvo}' não existe no CSV. Colunas: {list(df.columns)}")

    # converte colunas de texto que na verdade são números (ex.: "1.234,5")
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            conv = pd.to_numeric(df[c].astype(str).str.replace(cfg.decimal, ".", regex=False)
                                 if cfg.decimal != "." else df[c], errors="coerce")
            if conv.notna().mean() > 0.95:
                df[c] = conv

    gerar = cfg.gerar or {}
    for c, ks in (gerar.get("atrasos") or {}).items():
        for k in ks:
            df[f"{c}-{int(k)}"] = df[c].shift(int(k))
    for c, ws in (gerar.get("janelas") or {}).items():
        for w in ws:
            df[f"{c}_med{int(w)}"] = df[c].rolling(int(w)).mean()
            df[f"{c}_dp{int(w)}"] = df[c].rolling(int(w)).std()
    if cfg.deslocamento_alvo:
        df[cfg.alvo] = df[cfg.alvo].shift(-int(cfg.deslocamento_alvo))

    if cfg.entradas == "todas" or cfg.entradas is None:
        entradas = [c for c in df.columns if c != cfg.alvo and c not in (cfg.excluir or [])
                    and pd.api.types.is_numeric_dtype(df[c])]
    else:
        entradas = list(cfg.entradas)
        faltam = [c for c in entradas if c not in df]
        if faltam:
            raise ValueError(f"Entradas que não existem no CSV (nem foram geradas): {faltam}")
    nao_num = [c for c in entradas + [cfg.alvo] if not pd.api.types.is_numeric_dtype(df[c])]
    if nao_num:
        raise ValueError(f"Colunas não numéricas: {nao_num}. Ajuste 'separador'/'decimal' ou exclua-as.")
    if not entradas:
        raise ValueError("Nenhuma entrada numérica encontrada.")

    antes = len(df)
    df = df[entradas + [cfg.alvo]].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    rel.update({"linhas_removidas": antes - len(df), "linhas_usadas": len(df), "entradas": entradas,
                "alvo": cfg.alvo})
    if len(df) < 200:
        raise ValueError(f"Só {len(df)} linhas válidas: poucas para validação temporal.")
    if df[cfg.alvo].nunique() < 3:
        raise ValueError("O alvo tem menos de 3 valores distintos.")
    return df, entradas, rel


# ── 2. Modelo ───────────────────────────────────────────────────────────────

@dataclass
class Modelo:
    """Rede bayesiana treinada + discretização, pronta para estimar."""
    bn: object
    disc: D.Discretizacao
    entradas: list[str]
    alvo: str
    bins_entrada: int
    bins_alvo: int
    info: dict = field(default_factory=dict)
    _redes: dict = field(default_factory=dict, repr=False)

    def rede(self, tipo: str) -> Q.RedeQuantizada:
        if tipo not in self._redes:
            self._redes[tipo] = Q.RedeQuantizada(self.bn, tipo)
        return self._redes[tipo]

    def nbytes(self, tipo: str) -> int:
        return self.rede(tipo).nbytes

    def discretizar(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df.copy()
        for c in self.entradas + [self.alvo]:
            if c not in x:
                x[c] = 0.0           # coluna ausente: valor qualquer, não entra como evidência
        return self.disc.transformar(x)

    def estimar(self, df: pd.DataFrame, presentes: list[str] | None = None, tipo: str = "uint8",
                alfa: float = 0.10) -> dict:
        """Estimativa contínua, intervalo (1-alfa) e posterior para cada linha de ``df``."""
        presentes = self.entradas if presentes is None else [p for p in presentes if p in self.entradas]
        motor = I.MotorInferencia(self.rede(tipo), ARITMETICA[tipo])
        post, sem = motor.posterior_e_suporte(I.evidencias(self.discretizar(df), presentes), self.alvo)
        lo, hi = M.intervalo_preditivo(post, self.disc.bordas[self.alvo], alfa)
        return {"estimativa": M.estimativa_continua(post, self.disc.medias_alvo),
                "inferior": lo, "superior": hi, "posterior": post, "sem_suporte": sem}

    def arestas(self) -> list[tuple[str, str]]:
        return sorted(self.bn.edges())

    def manto(self) -> set[str]:
        """Manto de Markov do alvo: pais, filhos e outros pais dos filhos. Com essas
        variáveis observadas, as demais não mudam a estimativa."""
        pais = set(self.bn.predecessors(self.alvo))
        filhos = set(self.bn.successors(self.alvo))
        coPais = {p for f in filhos for p in self.bn.predecessors(f)}
        return (pais | filhos | coPais) - {self.alvo}

    def dot(self, desligados=(), destacar_manto: bool = True) -> str:
        """Grafo da rede em DOT. Sensores desligados ficam cinza e tracejados; o manto
        de Markov do alvo recebe borda grossa."""
        desligados = set(desligados or ())
        manto = self.manto() if destacar_manto else set()
        linhas = ["digraph RB {", '  rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", '
                  'fillcolor="#ffffff", color="#8a94a6", fontname="Helvetica", fontcolor="#14213d"]; '
                  'edge [color="#8a94a6"];',
                  f'  "{self.alvo}" [fillcolor="#14213d", fontcolor="white", color="#14213d", penwidth=2];']
        for n in self.bn.nodes():
            if n == self.alvo:
                continue
            if n in desligados:
                linhas.append(f'  "{n}" [fillcolor="#eceef2", fontcolor="#9aa3b2", color="#b8bfcc", '
                              'style="rounded,filled,dashed"];')
            elif n in manto:
                linhas.append(f'  "{n}" [penwidth=2.2, color="#14213d"];')
            else:
                linhas.append(f'  "{n}";')
        for u, v in self.arestas():
            extra = ' [style=dashed, color="#c3c9d4"]' if u in desligados or v in desligados else ""
            linhas.append(f'  "{u}" -> "{v}"{extra};')
        return "\n".join(linhas + ["}"])

    def salvar(self, caminho: str):
        with open(caminho, "wb") as f:
            pickle.dump({k: v for k, v in self.__dict__.items() if k != "_redes"}, f)

    @staticmethod
    def carregar(caminho: str) -> "Modelo":
        with open(caminho, "rb") as f:
            return Modelo(**pickle.load(f))


def treinar(df: pd.DataFrame, idx, entradas, alvo, bins_entrada, bins_alvo,
            max_pais=3, pontuacao="bic") -> Modelo:
    d = D.Discretizacao(list(entradas), int(bins_entrada), n_bins_alvo=int(bins_alvo), alvo=alvo)
    d.ajustar(df.iloc[idx])
    bn, info = E.aprender(d.transformar(df.iloc[idx]), pontuacao=pontuacao, max_indegree=int(max_pais))
    return Modelo(bn, d, list(entradas), alvo, int(bins_entrada), int(bins_alvo), info)


def selecionar_bins(df, itr, cfg: Config, entradas, intervalo=10):
    """Escolhe (bins_entrada, bins_alvo) pelo MAE nos últimos 20 % do treino da dobra."""
    ge, ga = cfg.grade_entrada, cfg.grade_alvo
    if len(ge) == 1 and len(ga) == 1:
        return pd.DataFrame([{"bins_entrada": ge[0], "bins_alvo": ga[0], "val_mae": np.nan}]), ge[0], ga[0]
    n = len(itr)
    a, v = itr[: int(n * .8)], itr[int(n * .8) + intervalo:]
    linhas = []
    for bi in ge:
        for by in ga:
            m = treinar(df, a, entradas, cfg.alvo, bi, by, cfg.max_pais, cfg.pontuacao)
            est = m.estimar(df.iloc[v], tipo="float64")["estimativa"]
            linhas.append({"bins_entrada": bi, "bins_alvo": by,
                           "val_mae": M.regressao(df[cfg.alvo].values[v], est)["mae"],
                           "arestas": len(m.arestas())})
    s = pd.DataFrame(linhas)
    best = s.loc[s.val_mae.idxmin()]
    return s, int(best.bins_entrada), int(best.bins_alvo)


def _linhas_de_base(nomes):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    fab = {"regressao_linear": lambda: LinearRegression(),
           "floresta": lambda: RandomForestRegressor(100, min_samples_leaf=5, random_state=0),
           "mlp": lambda: make_pipeline(StandardScaler(), MLPRegressor(
               hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=300, random_state=0))}
    return {NOMES_BASE[n]: fab[n]() for n in nomes}


# ── 3. Execução completa ────────────────────────────────────────────────────

def executar(cfg: Config, df: pd.DataFrame | None = None,
             progresso: Callable[[float, str], None] | None = None, salvar: bool = True) -> dict:
    """Roda a avaliação completa e (opcionalmente) grava tudo em ``cfg.pasta_saida``."""
    from sklearn.linear_model import LinearRegression

    def avisar(frac, msg):
        if progresso:
            progresso(min(max(frac, 0.0), 1.0), msg)

    t0 = time.time()
    avisar(0.0, "Lendo e preparando os dados")
    df, V, rel = carregar_dados(cfg, df)
    alvo = cfg.alvo
    val = cfg.validacao
    gap = int(val.get("intervalo", 10))
    dobras = D.rolling_origin(len(df), k=int(val.get("dobras", 5)),
                              frac_treino_inicial=float(val.get("frac_treino_inicial", .5)), gap=gap)
    sel_all, princ, falhas, incerteza, fora_faixa = [], [], [], [], []
    modelo = None
    for i, (itr, ite) in enumerate(dobras):
        base_frac, passo = i / len(dobras), 1 / len(dobras)
        avisar(base_frac, f"Dobra {i + 1}/{len(dobras)}: escolhendo os bins")
        s, bi, by = selecionar_bins(df, itr, cfg, V, intervalo=gap)
        s["dobra"] = i
        sel_all.append(s)
        avisar(base_frac + .45 * passo, f"Dobra {i + 1}/{len(dobras)}: treinando (bins {bi}/{by})")
        modelo = treinar(df, itr, V, alvo, bi, by, cfg.max_pais, cfg.pontuacao)
        te = df.iloc[ite]
        yc = te[alvo].to_numpy()
        ests = {}
        for tipo in cfg.tipos:
            t1 = time.perf_counter()
            r = modelo.estimar(te, tipo=tipo)
            dt = time.perf_counter() - t1
            ests[tipo] = r["estimativa"]
            princ.append({"dobra": i, "bins_entrada": bi, "bins_alvo": by, "modelo": f"RB {tipo}",
                          **M.regressao(yc, r["estimativa"]), "bytes": modelo.nbytes(tipo),
                          "arestas": len(modelo.arestas()), "us_por_amostra": dt / len(te) * 1e6,
                          "dif_media_f64": float(np.mean(np.abs(r["estimativa"] - ests["float64"]))),
                          "dif_max_f64": float(np.max(np.abs(r["estimativa"] - ests["float64"]))),
                          "sem_suporte": float(np.mean(r["sem_suporte"]))})
        Xtr, ytr, Xte = df.iloc[itr][V], df.iloc[itr][alvo].to_numpy(), te[V]
        fora = {v: float(((Xte[v] < Xtr[v].min()) | (Xte[v] > Xtr[v].max())).mean()) for v in V}
        fora[alvo] = float(((yc < ytr.min()) | (yc > ytr.max())).mean())
        fora_faixa.append({"dobra": i, **fora})
        avisar(base_frac + .6 * passo, f"Dobra {i + 1}/{len(dobras)}: linhas de base")
        modelos_base = _linhas_de_base(cfg.linhas_de_base)
        for nome, m in modelos_base.items():
            m.fit(Xtr, ytr)
            princ.append({"dobra": i, "bins_entrada": bi, "bins_alvo": by, "modelo": nome,
                          **M.regressao(yc, m.predict(Xte)), "bytes": len(pickle.dumps(m))})
        lr = modelos_base.get("Regressão linear") or LinearRegression().fit(Xtr, ytr)
        medias = Xtr.mean()
        avisar(base_frac + .75 * passo, f"Dobra {i + 1}/{len(dobras)}: queda de sensores")
        tipo_q = "uint8" if "uint8" in cfg.tipos else cfg.tipos[-1]
        for k in range(0, min(int(cfg.falhas_max), len(V) - 1) + 1):
            for falt in combinations(V, k):
                pres = [v for v in V if v not in falt]
                rot = "nenhum" if not falt else " + ".join(falt)
                for tipo in sorted({"float64", tipo_q}):
                    r = modelo.estimar(te, pres, tipo)
                    falhas.append({"dobra": i, "ausentes": rot, "n_ausentes": k, "modelo": f"RB {tipo}",
                                   **M.regressao(yc, r["estimativa"])})
                    incerteza.append({"dobra": i, "ausentes": rot, "n_ausentes": k, "tipo": tipo,
                                      "cobertura_90": float(np.mean((yc >= r["inferior"]) & (yc <= r["superior"]))),
                                      "largura_media": float(np.mean(r["superior"] - r["inferior"])),
                                      "sem_suporte": float(np.mean(r["sem_suporte"]))})
                Xi = Xte.copy()
                for v in falt:
                    Xi[v] = medias[v]
                falhas.append({"dobra": i, "ausentes": rot, "n_ausentes": k, "modelo": "RL + imputação pela média",
                               **M.regressao(yc, lr.predict(Xi))})
                lr2 = LinearRegression().fit(Xtr[pres], ytr)
                falhas.append({"dobra": i, "ausentes": rot, "n_ausentes": k, "modelo": "Banco de RLs",
                               **M.regressao(yc, lr2.predict(Xte[pres]))})

    res = {"selecao": pd.concat(sel_all, ignore_index=True), "principal": pd.DataFrame(princ),
           "falhas": pd.DataFrame(falhas), "incerteza": pd.DataFrame(incerteza)}
    p = res["principal"]
    res["resumo"] = {
        "nome": cfg.nome, "alvo": alvo, "unidade": cfg.unidade, "entradas": V,
        "dados": rel, "dobras": len(dobras), "duracao_s": round(time.time() - t0, 1),
        "mae_por_modelo": p.groupby("modelo").mae.mean().round(4).to_dict(),
        "bytes_por_tipo": {f"RB {t}": int(p[p.modelo == f"RB {t}"].bytes.mean()) for t in cfg.tipos},
        # fração do teste fora da faixa vista no treino (a rede discretizada não extrapola)
        "fora_da_faixa": {k: round(float(v), 4) for k, v in pd.DataFrame(fora_faixa).drop(columns="dobra").max().items()},
        # fração do teste sem suporte (posterior uniforme), pior cenário de ausência por formato
        "sem_suporte": _pior_sem_suporte(res["incerteza"]),
        "ultima_dobra": {"teste_inicio": int(dobras[-1][1][0]), "teste_fim": int(dobras[-1][1][-1]) + 1,
                         "bins_entrada": modelo.bins_entrada, "bins_alvo": modelo.bins_alvo,
                         "arestas": [list(a) for a in modelo.arestas()]},
    }
    res["modelo"] = modelo
    res["dados"] = df
    if salvar:
        avisar(0.99, "Gravando resultados")
        gravar(cfg, res)
    avisar(1.0, "Concluído")
    return res


def _pior_sem_suporte(inc: pd.DataFrame) -> dict:
    """Por formato: maior fração média (nas dobras) de amostras sem suporte e o cenário em que ocorre."""
    if inc.empty or "sem_suporte" not in inc:
        return {}
    m = inc.groupby(["tipo", "ausentes"]).sem_suporte.mean().reset_index()
    saida = {}
    for tipo, sub in m.groupby("tipo"):
        r = sub.loc[sub.sem_suporte.idxmax()]
        saida[tipo] = {"fracao_max": round(float(r.sem_suporte), 4),
                       "ausentes": r.ausentes if r.sem_suporte > 0 else None}
    return saida


def gravar(cfg: Config, res: dict):
    pasta = cfg.pasta_saida
    os.makedirs(pasta, exist_ok=True)
    for nome in ("selecao", "principal", "falhas", "incerteza"):
        res[nome].to_csv(os.path.join(pasta, f"{nome}.csv"), index=False)
    with open(os.path.join(pasta, "resumo.json"), "w", encoding="utf-8") as f:
        json.dump(res["resumo"], f, ensure_ascii=False, indent=2)
    cfg.salvar(os.path.join(pasta, "config_usada.yaml"))
    res["modelo"].salvar(os.path.join(pasta, "modelo_ultima_dobra.pkl"))


def ler_resultados(cfg: Config) -> dict:
    """Lê os resultados gravados por ``gravar`` (aceita o nome antigo "int8" do formato uint8)."""
    p = cfg.pasta_saida
    res = {n: pd.read_csv(os.path.join(p, f"{n}.csv")) for n in ("selecao", "principal", "falhas", "incerteza")}
    antigos = {"RB int8": "RB uint8", "int8": "uint8"}
    res = {n: df.replace(antigos) for n, df in res.items()}
    with open(os.path.join(p, "resumo.json"), encoding="utf-8") as f:
        texto = f.read().replace('"RB int8"', '"RB uint8"').replace('"int8"', '"uint8"')
    res["resumo"] = json.loads(texto)
    mod = os.path.join(p, "modelo_ultima_dobra.pkl")
    res["modelo"] = Modelo.carregar(mod) if os.path.exists(mod) else None
    return res


def contexto_ultima_dobra(cfg: Config, res: dict, df: pd.DataFrame | None = None) -> dict:
    """Treino e teste da última dobra, para análises sobre o modelo gravado."""
    if df is None:
        df = res.get("dados")
    if df is None:
        df, _, _ = carregar_dados(cfg)
    ud = res["resumo"]["ultima_dobra"]
    gap = int(cfg.validacao.get("intervalo", 10))
    return {"treino": df.iloc[: max(1, ud["teste_inicio"] - gap)],
            "teste": df.iloc[ud["teste_inicio"]: ud["teste_fim"]], "dados": df}


def calibracao_ultima_dobra(modelo: Modelo, teste: pd.DataFrame, tipos=("float64", "uint8")) -> pd.DataFrame:
    """Cobertura observada × nominal dos intervalos da rede no teste da última dobra."""
    linhas = []
    y = teste[modelo.alvo].to_numpy()
    for tipo in tipos:
        r = modelo.estimar(teste, tipo=tipo)
        for c in M.calibracao(r["posterior"], modelo.disc.bordas[modelo.alvo], y):
            linhas.append({"tipo": tipo, **c})
    return pd.DataFrame(linhas)


def tabela_resumo(res: dict) -> pd.DataFrame:
    """Média por modelo nas dobras (tabela principal)."""
    p = res["principal"]
    t = p.groupby("modelo", sort=False).agg(MAE=("mae", "mean"), MAE_dp=("mae", "std"), RMSE=("rmse", "mean"),
                                            MAPE=("mape", "mean"), R2=("r2", "mean"), bytes=("bytes", "mean"))
    return t.reset_index()
