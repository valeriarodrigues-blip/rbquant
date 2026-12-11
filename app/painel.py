"""Painel do rbquant.  Abra com:   python -m rbquant painel

Roda no seu computador: os dados não saem da máquina.
Para abrir direto em inglês:  http://localhost:8501/?lang=en
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="rbquant", page_icon="📈", layout="wide",
                   initial_sidebar_state="collapsed")

import estilo  # noqa: E402
import i18n  # noqa: E402
from i18n import t  # noqa: E402

i18n.iniciar()
estilo.aplicar()

# A primeira importação do pgmpy (que traz o torch) leva de 1 a 3 minutos no Windows.
if "comum" not in sys.modules:
    aviso = st.empty()
    aviso.info(t("Carregando as bibliotecas (pgmpy e torch). Na primeira vez isso leva de 1 a 3 minutos; "
                 "depois fica instantâneo. Não feche esta aba.",
                 "Loading libraries (pgmpy and torch). The first time this takes 1 to 3 minutes; "
                 "afterwards it is instant. Do not close this tab."), icon=":material/hourglass_top:")
    import comum as C  # noqa: E402
    import paginas as P  # noqa: E402
    aviso.empty()
else:
    import comum as C  # noqa: E402
    import paginas as P  # noqa: E402

P.PAGINA.update({
    "inicio": st.Page(P.inicio, title=t("Visão geral", "Overview"), icon=":material/home:", default=True),
    "dados": st.Page(P.dados, title=t("1 · Dados", "1 · Data"), icon=":material/table_chart:", url_path="dados"),
    "treinar": st.Page(P.treinar, title=t("2 · Treinar e avaliar", "2 · Train and evaluate"),
                       icon=":material/model_training:", url_path="treinar"),
    "falhas": st.Page(P.falhas, title=t("3 · Queda de sensores", "3 · Sensor dropouts"), icon=":material/sensors_off:",
                      url_path="falhas"),
    "tempo_real": st.Page(P.tempo_real, title=t("4 · Tempo real", "4 · Real time"), icon=":material/monitor_heart:",
                          url_path="tempo-real"),
})
nav = st.navigation(list(P.PAGINA.values()), position="top")


def _trocou_idioma():
    novo = st.session_state.get("idioma_sel")
    if novo in i18n.IDIOMAS:
        st.session_state["lang"] = novo
        i18n.salvar(novo)


# ── Idioma e base, no topo de todas as páginas ──────────────────────────────
configs = C.listar_configs()
nomes = [os.path.splitext(os.path.basename(c))[0] for c in configs]
esq, meio, dir_ = st.columns([2.6, 0.9, 1.3], vertical_alignment="bottom")
with meio:
    st.session_state["idioma_sel"] = i18n.idioma()   # o seletor sempre mostra o idioma atual
    st.segmented_control("Idioma · Language", list(i18n.IDIOMAS), key="idioma_sel",
                         format_func=lambda k: {"pt": "PT", "en": "EN"}[k], on_change=_trocou_idioma,
                         help="Português / English")
with dir_:
    if configs:
        # base pedida por outra página (ex.: recém-criada em Dados) ou a última usada
        if "base_pendente" in st.session_state:
            st.session_state["base_sel"] = st.session_state.pop("base_pendente")
        if st.session_state.get("base_sel") not in nomes:
            ultima = C.ultima_base()
            st.session_state["base_sel"] = ultima if ultima in nomes else nomes[0]
        escolha = st.selectbox(t("Base de dados", "Dataset"), nomes, key="base_sel",
                               help=t("Cada base é um arquivo em configs/. Crie novas em Dados → Nova base.",
                                      "Each dataset is a file in configs/. Create new ones under Data → New dataset."))
        caminho = configs[nomes.index(escolha)]
        if caminho != st.session_state.get("cfg_caminho"):
            try:
                C.selecionar_config(caminho)
                C.lembrar_base(escolha)
            except Exception as e:
                st.error(t("Erro na configuração: {e}", "Configuration error: {e}", e=e))
    else:
        st.caption(t("Nenhuma base em configs/. Crie uma em Dados → Nova base.",
                     "No dataset in configs/. Create one under Data → New dataset."))
with esq:
    cfg = C.cfg_atual()
    if cfg is not None and not os.path.exists(cfg.caminho_dados):
        st.error(t("O arquivo de dados desta base não foi encontrado: `{p}`",
                   "The data file for this dataset was not found: `{p}`", p=cfg.caminho_dados))
    if os.environ.get("PYTHONHASHSEED") != "0":
        st.warning(t("Para resultados reproduzíveis, abra o painel com `python -m rbquant painel`.",
                     "For reproducible results, open the dashboard with `python -m rbquant painel`."),
                   icon=":material/warning:")

nav.run()
