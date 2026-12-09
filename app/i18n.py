"""Idioma do painel (português ou inglês).

Cada texto fica escrito nas duas línguas, lado a lado no código:  t("Dados", "Data").
O idioma vem, nesta ordem: do endereço (?lang=en ou ?lang=pt), da escolha feita no painel,
da última escolha salva em .painel_idioma, e por fim português.
"""
from __future__ import annotations

import os

import streamlit as st

IDIOMAS = {"pt": "Português", "en": "English"}
_ARQ = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".painel_idioma")


def _salvo():
    try:
        with open(_ARQ, encoding="utf-8") as f:
            v = f.read().strip()
        return v if v in IDIOMAS else None
    except OSError:
        return None


def salvar(lang):
    try:
        with open(_ARQ, "w", encoding="utf-8") as f:
            f.write(lang)
    except OSError:
        pass


def iniciar():
    """Define st.session_state['lang'] antes de desenhar a página.

    O idioma fica numa chave comum (não de widget), porque o Streamlit apaga o estado dos widgets
    ao trocar de página; o seletor PT/EN só copia o valor para lá."""
    try:
        q = st.query_params.get("lang")
    except Exception:
        q = None
    if q in IDIOMAS and st.session_state.get("_lang_url") != q:
        st.session_state["_lang_url"] = q          # o endereço só manda na primeira vez
        st.session_state["lang"] = q
    if st.session_state.get("lang") not in IDIOMAS:
        st.session_state["lang"] = _salvo() or "pt"


def idioma() -> str:
    lang = st.session_state.get("lang")
    return lang if lang in IDIOMAS else "pt"


def en() -> bool:
    return idioma() == "en"


def t(pt: str, en_: str | None = None, **campos) -> str:
    texto = en_ if (en_ is not None and en()) else pt
    return texto.format(**campos) if campos else texto


# Nomes dos modelos que saem do pipeline (em português) e como aparecem em inglês.
MODELOS_EN = {
    "RB float64": "BN float64", "RB float32": "BN float32", "RB float16": "BN float16", "RB uint8": "BN uint8",
    "Regressão linear": "Linear regression", "Floresta aleatória": "Random forest", "MLP (64-32)": "MLP (64-32)",
    "Banco de RLs": "LR bank", "RL + imputação pela média": "LR + mean imputation", "Medido": "Measured",
}


def modelo(nome: str) -> str:
    return MODELOS_EN.get(nome, nome) if en() else nome
