"""Visual do painel: faixa de navegação azul-marinho, página em branco acinzentado.

Fonte Archivo (grotesca industrial, servida de app/static, funciona sem internet);
títulos na largura expandida. Cores dos dados ficam em comum.COR.
"""
import streamlit as st

CSS = """
<style>
/* Archivo (licença SIL OFL) servida localmente pelo próprio painel */
@font-face { font-family: 'Archivo'; font-style: normal; font-display: swap;
  font-weight: 100 900; font-stretch: 62% 125%;
  src: url('app/static/archivo-latin-wdth-normal.woff2') format('woff2-variations');
  unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308,
    U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD; }
@font-face { font-family: 'Archivo'; font-style: normal; font-display: swap;
  font-weight: 100 900; font-stretch: 62% 125%;
  src: url('app/static/archivo-latin-ext-wdth-normal.woff2') format('woff2-variations');
  unicode-range: U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329,
    U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0, U+2113, U+2C60-2C7F, U+A720-A7FF; }

:root {
  --marinho: #0c1a33;
  --marinho-2: #13274a;
  --fundo: #f2f4f7;
  --superficie: #ffffff;
  --linha: #d6dce6;
  --texto: #14213d;
  --texto-2: #4a5568;
  --nav-texto: #c9d3e6;
  --uint8: #eda100;
}

/* Fonte: tudo menos os ícones e o código */
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
.stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricLabel"],
.stApp [data-testid="stMarkdownContainer"], .stApp table, .stApp td, .stApp th {
  font-family: 'Archivo', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.stApp h1, .stApp h2, .stApp h3 {
  font-family: 'Archivo', system-ui, sans-serif;
  font-stretch: 115%;
  letter-spacing: -0.01em;
  color: var(--marinho);
}
.stApp h1 { font-weight: 750; line-height: 1.1; }
.stApp h2, .stApp h3 { font-weight: 650; }
.stApp p, .stApp li { line-height: 1.55; }

/* Foco sempre visível para quem navega pelo teclado */
.stApp a:focus-visible, .stApp button:focus-visible, .stApp [role="tab"]:focus-visible,
.stApp input:focus-visible, .stApp [tabindex]:focus-visible {
  outline: 2px solid #2a78d6 !important;
  outline-offset: 2px;
}

/* Faixa de navegação do topo em azul-marinho */
header[data-testid="stHeader"] { background: var(--marinho) !important; border-bottom: 1px solid var(--marinho-2); }
header[data-testid="stHeader"] a[data-testid="stTopNavLink"] p,
header[data-testid="stHeader"] a[data-testid="stTopNavLink"] [data-testid="stIconMaterial"] {
  color: var(--nav-texto) !important;
}
header[data-testid="stHeader"] a[data-testid="stTopNavLink"]:hover { background: rgba(255, 255, 255, 0.08) !important; }
header[data-testid="stHeader"] a[data-testid="stTopNavLink"][aria-current="page"] {
  background: rgba(255, 255, 255, 0.14) !important;
}
header[data-testid="stHeader"] a[data-testid="stTopNavLink"][aria-current="page"] p,
header[data-testid="stHeader"] a[data-testid="stTopNavLink"][aria-current="page"] [data-testid="stIconMaterial"] {
  color: #ffffff !important; font-weight: 650;
}
header[data-testid="stHeader"] button, header[data-testid="stHeader"] button svg,
header[data-testid="stHeader"] [data-testid="stIconMaterial"] { color: var(--nav-texto) !important; fill: currentColor; }
header[data-testid="stHeader"] a:focus-visible, header[data-testid="stHeader"] button:focus-visible {
  outline-color: #ffffff !important;
}

/* Números de destaque */
.leituras { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 0; border: 1px solid var(--linha); border-radius: 14px; overflow: hidden;
  background: var(--superficie); margin: 0.5rem 0 1.2rem; box-shadow: 0 1px 2px rgba(12, 26, 51, 0.06); }
.leitura { padding: 1.1rem 1.25rem 1.2rem; border-right: 1px solid var(--linha); }
.leitura:last-child { border-right: none; }
.leitura .rotulo { color: var(--texto-2); font-size: 0.92rem; margin: 0 0 0.35rem; }
.leitura .valor { color: var(--marinho); font-size: 2.3rem; font-weight: 700; font-stretch: 112%;
  line-height: 1.05; margin: 0; font-variant-numeric: tabular-nums; }
.leitura .valor small { font-size: 1rem; font-weight: 500; color: var(--texto-2); margin-left: 0.25rem; }
.leitura .contexto { color: var(--texto-2); font-size: 0.88rem; margin: 0.45rem 0 0; }
.leitura.uint8 { box-shadow: inset 4px 0 0 var(--uint8); }
@media (max-width: 760px) { .leitura { border-right: none; border-bottom: 1px solid var(--linha); } }

/* Ilustração do sensor virtual, num painel azul-marinho sobre a página clara */
.painel-figura { background: var(--marinho); border-radius: 14px; padding: 1rem 1.1rem 0.6rem; }
.circuito { width: 100%; height: auto; display: block; }

.block-container { padding-top: 4.2rem; max-width: 1240px; }

/* Estado da estimativa (cor só quando algo pede atenção, como nas telas ISA-101) */
.estado { display: flex; gap: 0.9rem; align-items: center; border: 1px solid var(--linha); border-radius: 12px;
  background: var(--superficie); padding: 0.7rem 1rem; margin: 0.4rem 0 0.8rem; }
.estado .selo { font-weight: 700; font-size: 0.95rem; padding: 0.25rem 0.75rem; border-radius: 999px;
  white-space: nowrap; letter-spacing: 0.01em; }
.estado .texto { color: var(--texto-2); font-size: 0.93rem; margin: 0; }
.estado.ok .selo { background: #e7f1ea; color: #2f6145; }
.estado.atencao { border-left: 5px solid #b7791f; } .estado.atencao .selo { background: #fdf1dc; color: #7a4f0f; }
.estado.sem_suporte { border-left: 5px solid #c0392b; } .estado.sem_suporte .selo { background: #fbe4e1; color: #8e2a1f; }

/* Etapas numeradas do fluxo de trabalho */
.etapas { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 0.7rem; margin: 0.6rem 0 1rem;
  counter-reset: etapa; list-style: none; padding: 0; }
.etapa { background: var(--superficie); border: 1px solid var(--linha); border-radius: 12px; padding: 0.8rem 0.95rem; }
.etapa .cab { display: flex; align-items: center; gap: 0.55rem; margin: 0 0 0.3rem; font-weight: 650; color: var(--marinho); }
.etapa .num { width: 1.65rem; height: 1.65rem; border-radius: 50%; display: inline-flex; align-items: center;
  justify-content: center; font-size: 0.85rem; font-weight: 700; border: 2px solid var(--linha); color: var(--texto-2); }
.etapa.feita .num { background: var(--marinho); border-color: var(--marinho); color: #fff; }
.etapa p { color: var(--texto-2); font-size: 0.86rem; margin: 0; line-height: 1.45; }
.etapa .sit { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; margin-top: 0.45rem; color: #8a94a6; }
.etapa.feita .sit { color: #2f6145; }
</style>
"""


def aplicar():
    st.html(CSS)


def estado(nivel: str, selo: str, texto: str):
    """Selo do estado da estimativa: nivel em 'ok', 'atencao' ou 'sem_suporte'."""
    st.html(f'<div class="estado {nivel}" role="status"><span class="selo">{selo}</span>'
            f'<p class="texto">{texto}</p></div>')


def etapas(itens):
    """Etapas numeradas: [(numero, titulo, descricao, feita, situacao)]."""
    partes = [f'<li class="etapa{" feita" if feita else ""}"><p class="cab"><span class="num">{n}</span>{tit}</p>'
              f'<p>{desc}</p><p class="sit">{sit}</p></li>' for n, tit, desc, feita, sit in itens]
    st.html(f'<ol class="etapas">{"".join(partes)}</ol>')


def leituras(itens):
    """Faixa de números de destaque: [(rotulo, valor, unidade, contexto, destaque_int8)]."""
    partes = []
    for rotulo, valor, unidade, contexto, uint8 in itens:
        unid = f"<small>{unidade}</small>" if unidade else ""
        ctx = f'<p class="contexto">{contexto}</p>' if contexto else ""
        partes.append(f'<div class="leitura{" uint8" if uint8 else ""}" role="listitem"><p class="rotulo">{rotulo}</p>'
                      f'<p class="valor">{valor}{unid}</p>{ctx}</div>')
    st.html(f'<div class="leituras" role="list">{"".join(partes)}</div>')
