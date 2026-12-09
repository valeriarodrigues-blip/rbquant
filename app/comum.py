"""Funções compartilhadas pelas páginas do painel."""
from __future__ import annotations

import contextlib
import glob
import json
import os
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)

from rbquant.config import Config, carregar_config  # noqa: E402
from i18n import MODELOS_EN, en, t  # noqa: E402
from rbquant.pipeline import Modelo, carregar_dados  # noqa: E402

CONFIGS = os.path.join(RAIZ, "configs")

# Paleta validada; a cor segue a entidade.
COR = {"RB float64": "#2a78d6", "RB float32": "#eb6834", "RB float16": "#1baf7a", "RB uint8": "#eda100",
       "Regressão linear": "#52514e", "Floresta aleatória": "#8a8983", "MLP (64-32)": "#b5b4ad",
       "Banco de RLs": "#0b0b0b", "RL + imputação pela média": "#8a8983",
       "Medido": "#14213d"}
COR.update({MODELOS_EN[k]: v for k, v in list(COR.items()) if k in MODELOS_EN})   # mesmas cores em inglês
TINTA, TINTA2, GRADE = "#14213d", "#4a5568", "#dfe3ea"
FUNDO, SUPERFICIE, MARINHO = "#f2f4f7", "#ffffff", "#0c1a33"


# ── Configuração e dados ────────────────────────────────────────────────────

def listar_configs() -> list[str]:
    # exemplo_comentado.yaml é só um modelo para copiar; não é uma base de verdade
    return sorted(c for c in glob.glob(os.path.join(CONFIGS, "*.yaml"))
                  if os.path.basename(c) != "exemplo_comentado.yaml")


def cfg_atual() -> Config | None:
    return st.session_state.get("cfg")


@st.cache_data(show_spinner="Lendo os dados…")
def _dados_cache(caminho_cfg: str, mtime_cfg: float, mtime_csv: float):
    cfg = carregar_config(caminho_cfg)
    return carregar_dados(cfg)


def dados_atuais():
    """(df, entradas, relatorio) da base selecionada, com cache."""
    cfg = cfg_atual()
    if cfg is None:
        return None
    csv = cfg.caminho_dados
    return _dados_cache(cfg.origem, os.path.getmtime(cfg.origem), os.path.getmtime(csv) if os.path.exists(csv) else 0)


def selecionar_config(caminho: str):
    cfg = carregar_config(caminho)
    if st.session_state.get("cfg_caminho") != caminho:
        for k in ("res", "rt", "res_origem"):
            st.session_state.pop(k, None)
    st.session_state["cfg"] = cfg
    st.session_state["cfg_caminho"] = caminho
    return cfg


ARQ_ULTIMA = os.path.join(RAIZ, ".painel_ultima_base")


def ultima_base():
    try:
        with open(ARQ_ULTIMA, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def lembrar_base(nome):
    try:
        with open(ARQ_ULTIMA, "w", encoding="utf-8") as f:
            f.write(nome)
    except OSError:
        pass


def exigir_base():
    cfg = cfg_atual()
    if cfg is None:
        st.info(t("Escolha uma base no topo da página (ou crie uma em **Dados**).",
                  "Choose a dataset at the top of the page (or create one under **Data**)."))
        st.stop()
    return cfg


# ── Resultados (em memória ou salvos em disco) ─────────────────────────────

def resultados_em_disco(cfg: Config) -> bool:
    return os.path.exists(os.path.join(cfg.pasta_saida, "resumo.json"))


def carregar_resultados(cfg: Config) -> dict:
    p = cfg.pasta_saida
    res = {n: pd.read_csv(os.path.join(p, f"{n}.csv")) for n in ("selecao", "principal", "falhas", "incerteza")}
    # resultados gravados antes da troca de nome do formato ("int8" -> "uint8")
    antigos = {"RB int8": "RB uint8", "int8": "uint8"}
    res = {n: df.replace(antigos) for n, df in res.items()}
    with open(os.path.join(p, "resumo.json"), encoding="utf-8") as f:
        texto = f.read().replace('"RB int8"', '"RB uint8"').replace('"int8"', '"uint8"')
    res["resumo"] = json.loads(texto)
    mod = os.path.join(p, "modelo_ultima_dobra.pkl")
    res["modelo"] = Modelo.carregar(mod) if os.path.exists(mod) else None
    return res


def resultados_atuais(permitir_disco=True) -> dict | None:
    if "res" in st.session_state:
        return st.session_state["res"]
    cfg = cfg_atual()
    if cfg is not None and permitir_disco and resultados_em_disco(cfg):
        try:
            st.session_state["res"] = carregar_resultados(cfg)
            st.session_state["res_origem"] = "disco"
            return st.session_state["res"]
        except Exception as e:  # pasta antiga/incompleta
            st.warning(t("Não consegui ler os resultados salvos em {p}: {e}",
                         "Could not read the saved results in {p}: {e}", p=cfg.pasta_saida, e=e))
    return None


# ── Formatação ─────────────────────────────────────────────────────────────

def num(x, casas=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    if en():
        return f"{x:,.{casas}f}"
    return f"{x:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def tamanho(b):
    if b is None or (isinstance(b, float) and np.isnan(b)):
        return "–"
    b = float(b)
    return f"{num(b / 1024 ** 2, 1)} MB" if b >= 1024 ** 2 else f"{num(b / 1024, 1)} kB" if b >= 1024 else f"{int(b)} B"


def escala_cor(nomes):
    nomes = list(dict.fromkeys(nomes))
    return alt.Scale(domain=nomes, range=[COR.get(n, "#8a8983") for n in nomes])


def rotulo_unidade(cfg) -> str:
    return f" ({cfg.unidade})" if cfg and cfg.unidade else ""


# ── Preparo para execuções longas ──────────────────────────────────────────

def na_onedrive() -> bool:
    return "onedrive" in RAIZ.lower()


@contextlib.contextmanager
def manter_acordado():
    """Durante a execução, impede o Windows de suspender e de apagar a tela.

    Usa SetThreadExecutionState (só Windows); ao terminar, devolve o comportamento normal.
    Em outros sistemas não faz nada.
    """
    if sys.platform != "win32":
        yield
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
    try:
        yield
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)


def antes_de_executar(chave: str, duracao: str, energia: bool = False) -> bool:
    """Lista de preparo; devolve True quando todos os itens foram marcados."""
    itens = [t("O notebook está ligado na tomada.", "The laptop is plugged in."),
             t("Vou deixar esta aba e o terminal do VS Code abertos, sem trocar de página, até terminar.",
               "I will keep this tab and the VS Code terminal open, without changing page, until it finishes.")]
    if na_onedrive():
        itens.append(t("Pausei a sincronização do OneDrive (a pasta do projeto está dentro do OneDrive): "
                       "ícone da nuvem perto do relógio → engrenagem → Pausar sincronização.",
                       "I paused OneDrive sync (the project folder is inside OneDrive): "
                       "cloud icon near the clock → gear → Pause syncing."))
    if energia:
        itens += [t("Fechei os outros programas: navegador com outras abas, WhatsApp, Teams, música.",
                    "I closed other programs: browser with other tabs, messaging apps, music."),
                  t("Escolhi um modo de energia fixo (Configurações → Sistema → Energia) e não vou mudá-lo.",
                    "I chose a fixed power mode (Settings → System → Power) and will not change it."),
                  t("Não vou usar o computador durante a medição.", "I will not use the computer during the measurement.")]
    with st.container(border=True):
        st.markdown(t("**Antes de executar** · leva {d}", "**Before running** · takes {d}", d=duracao))
        marcados = [st.checkbox(x, key=f"{chave}_{i}") for i, x in enumerate(itens)]
        st.caption(t("Enquanto a execução durar, o próprio painel impede o Windows de suspender e de apagar a "
                     "tela. Se o computador desligar ou a aba for fechada, a execução é interrompida e é preciso "
                     "começar de novo.",
                     "While it runs, the dashboard keeps Windows from sleeping and turning off the screen. "
                     "If the computer shuts down or the tab is closed, the run stops and must be restarted."))
    return all(marcados)
