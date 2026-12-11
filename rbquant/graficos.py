"""Gráficos dos resultados (Altair / Vega-Lite), usados pelo painel e pelo relatório HTML.

Estilo inspirado nas telas industriais de alto desempenho (ISA-101): fundo neutro,
cinzas para o contexto e cor reservada para o que pede atenção ou identifica a rede.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metricas as M

# ── Paleta ──────────────────────────────────────────────────────────────────
COR = {"RB float64": "#2a78d6", "RB float32": "#eb6834", "RB float16": "#1baf7a", "RB uint8": "#eda100",
       "Regressão linear": "#52514e", "Floresta aleatória": "#8a8983", "MLP (64-32)": "#b5b4ad",
       "Banco de RLs": "#0b0b0b", "RL + imputação pela média": "#8a8983", "Medido": "#14213d"}
MODELOS_EN = {
    "RB float64": "BN float64", "RB float32": "BN float32", "RB float16": "BN float16", "RB uint8": "BN uint8",
    "Regressão linear": "Linear regression", "Floresta aleatória": "Random forest", "MLP (64-32)": "MLP (64-32)",
    "Banco de RLs": "LR bank", "RL + imputação pela média": "LR + mean imputation", "Medido": "Measured",
}
COR.update({MODELOS_EN[k]: v for k, v in list(COR.items()) if k in MODELOS_EN})
TINTA, TINTA2, GRADE, NEUTRO = "#14213d", "#4a5568", "#dfe3ea", "#8a94a6"
STATUS = {"ok": "#3f7d58", "atencao": "#b7791f", "sem_suporte": "#c0392b"}
FONTE = "Archivo, system-ui, -apple-system, Segoe UI, sans-serif"


def _alt():
    import altair as alt
    return alt


def tr(idioma: str, pt: str, en: str | None = None, **campos) -> str:
    texto = en if (idioma == "en" and en is not None) else pt
    return texto.format(**campos) if campos else texto


def nome(m: str, idioma: str) -> str:
    return MODELOS_EN.get(m, m) if idioma == "en" else m


def escala_cor(nomes):
    alt = _alt()
    nomes = list(dict.fromkeys(nomes))
    return alt.Scale(domain=nomes, range=[COR.get(n, NEUTRO) for n in nomes])


def tema(chart):
    """Aparência comum (fonte, grade discreta, sem borda)."""
    return (chart.configure(font=FONTE)
            .configure_axis(gridColor=GRADE, domainColor="#b8bfcc", tickColor="#b8bfcc",
                            labelColor=TINTA2, titleColor=TINTA2, labelFontSize=11, titleFontSize=12)
            .configure_legend(labelColor=TINTA2, titleColor=TINTA2, labelFontSize=11)
            .configure_view(stroke=None))


def tipo_quantizado(nomes_modelos) -> str:
    nomes = set(nomes_modelos)
    return next((t for t in ("uint8", "float16", "float32") if f"RB {t}" in nomes), "float64")


# ── Treinar e avaliar ───────────────────────────────────────────────────────

def mae_por_modelo(tb: pd.DataFrame, idioma="pt", u=""):
    alt = _alt()
    g = tb[["modelo", "MAE"]].copy()
    g["modelo"] = g.modelo.map(lambda m: nome(m, idioma))
    base = alt.Chart(g).encode(y=alt.Y("modelo:N", sort=list(g.modelo), title=None),
                               x=alt.X("MAE:Q", title=f"MAE{u}"),
                               tooltip=["modelo", alt.Tooltip("MAE:Q", format=",.2f")])
    return (base.mark_bar(cornerRadiusEnd=4, height=16).encode(
        color=alt.Color("modelo:N", scale=escala_cor(g.modelo), legend=None))
        + base.mark_text(align="left", dx=4, color=TINTA2).encode(text=alt.Text("MAE:Q", format=",.1f"))
    ).properties(height=36 * len(g) + 20)


def memoria_erro(tb: pd.DataFrame, idioma="pt", u=""):
    """Tamanho do modelo (bytes, escala log) × erro: o argumento da quantização numa figura."""
    alt = _alt()
    g = tb[["modelo", "MAE", "bytes"]].dropna().copy()
    g = g[g.bytes > 0]
    g["modelo"] = g.modelo.map(lambda m: nome(m, idioma))
    g["rede"] = g.modelo.str.startswith(("RB ", "BN "))
    g = g.sort_values("bytes").reset_index(drop=True)
    # rótulos curtos e alternados acima/abaixo para as redes (pontos próximos não se sobrepõem)
    g["rotulo"] = [m.split(" ", 1)[1] if r else m for m, r in zip(g.modelo, g.rede)]
    ordem_rede = g.rede.cumsum()
    g["dy"] = [(-12 if k % 2 == 1 else 16) if r else -10 for k, r in zip(ordem_rede, g.rede)]
    x = alt.X("bytes:Q", scale=alt.Scale(type="log"), axis=alt.Axis(format="~s"),
              title=tr(idioma, "tamanho do modelo (bytes, escala log)", "model size (bytes, log scale)"))
    y = alt.Y("MAE:Q", title=f"MAE{u}", scale=alt.Scale(zero=False))
    pontos = alt.Chart(g).mark_point(filled=True, size=140, stroke="white", strokeWidth=1).encode(
        x=x, y=y, color=alt.Color("modelo:N", scale=escala_cor(g.modelo), legend=None),
        shape=alt.Shape("rede:N", scale=alt.Scale(domain=[True, False], range=["diamond", "circle"]), legend=None),
        tooltip=["modelo", alt.Tooltip("MAE:Q", format=",.2f"), alt.Tooltip("bytes:Q", format=",.0f")])
    rotulos = alt.layer(*[
        alt.Chart(g[g.dy == d]).mark_text(align="center", dy=d, fontSize=11, color=TINTA2).encode(x=x, y=y, text="rotulo:N")
        for d in sorted(g.dy.unique())])
    linha = alt.Chart(g[g.rede]).mark_line(color="#eda100", strokeDash=[4, 3], opacity=0.7).encode(x=x, y=y)
    return (linha + pontos + rotulos).properties(height=300)


def erro_por_dobra(principal: pd.DataFrame, idioma="pt", u=""):
    """MAE de cada modelo em cada dobra temporal (a dobra 1 é o período de teste mais antigo)."""
    alt = _alt()
    tq = tipo_quantizado(principal.modelo)
    manter = [m for m in principal.modelo.unique() if not m.startswith("RB ") or m in ("RB float64", f"RB {tq}")]
    g = principal[principal.modelo.isin(manter)].groupby(["dobra", "modelo"], sort=False).mae.mean().reset_index()
    g["dobra"] = g.dobra + 1
    g["modelo"] = g.modelo.map(lambda m: nome(m, idioma))
    return alt.Chart(g).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("dobra:O", title=tr(idioma, "dobra temporal (período de teste, do mais antigo ao mais recente)",
                                    "temporal fold (test period, oldest to newest)"), axis=alt.Axis(labelAngle=0)),
        y=alt.Y("mae:Q", title=f"MAE{u}", scale=alt.Scale(zero=False)),
        color=alt.Color("modelo:N", scale=escala_cor(g.modelo), legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("dobra:O"), "modelo", alt.Tooltip("mae:Q", format=",.2f")]).properties(height=260)


def calibracao(cal: pd.DataFrame, idioma="pt"):
    """Cobertura observada × nominal; acima da diagonal = intervalo conservador."""
    alt = _alt()
    g = cal.copy()
    g["modelo"] = ("RB " + g.tipo).map(lambda m: nome(m, idioma))
    eixo = alt.Scale(domain=[0.4, 1.0])
    diag = alt.Chart(pd.DataFrame({"a": [0.4, 1.0]})).mark_line(color="#b8bfcc", strokeDash=[5, 4]).encode(
        x=alt.X("a:Q", scale=eixo), y=alt.Y("a:Q", scale=eixo))
    linhas = alt.Chart(g).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("nominal:Q", scale=eixo, axis=alt.Axis(format="%"),
                title=tr(idioma, "cobertura nominal do intervalo", "nominal interval coverage")),
        y=alt.Y("observada:Q", scale=eixo, axis=alt.Axis(format="%"),
                title=tr(idioma, "cobertura observada no teste", "observed coverage on test data")),
        color=alt.Color("modelo:N", scale=escala_cor(g.modelo), legend=alt.Legend(orient="top", title=None)),
        tooltip=["modelo", alt.Tooltip("nominal:Q", format=".0%"), alt.Tooltip("observada:Q", format=".1%"),
                 alt.Tooltip("largura:Q", format=",.2f")])
    return (diag + linhas).properties(height=280)


# ── Queda de sensores ───────────────────────────────────────────────────────

def importancia(falhas: pd.DataFrame, tq: str, idioma="pt", u=""):
    """Quanto o MAE sobe quando cada entrada falta sozinha (rede × RL com imputação)."""
    alt = _alt()
    modelos = [f"RB {tq}", "RL + imputação pela média"]
    f = falhas[falhas.modelo.isin(modelos)]
    base = f[f.n_ausentes == 0].groupby("modelo").mae.mean()
    um = f[f.n_ausentes == 1].groupby(["ausentes", "modelo"]).mae.mean().reset_index()
    if um.empty or base.empty:
        return None
    um["aumento"] = um.mae - um.modelo.map(base)
    ordem = (um[um.modelo == "RL + imputação pela média"].sort_values("aumento", ascending=False).ausentes.tolist()
             or sorted(um.ausentes.unique()))
    um["modelo"] = um.modelo.map(lambda m: nome(m, idioma))
    return alt.Chart(um).mark_bar(height=9, cornerRadiusEnd=3).encode(
        y=alt.Y("ausentes:N", sort=ordem, title=None, axis=alt.Axis(labelLimit=220)),
        yOffset=alt.YOffset("modelo:N"),
        x=alt.X("aumento:Q", title=tr(idioma, "aumento do MAE em relação a todas as entradas{u}",
                                      "MAE increase relative to all inputs{u}", u=u)),
        color=alt.Color("modelo:N", scale=escala_cor(um.modelo), legend=alt.Legend(orient="top", title=None)),
        tooltip=["ausentes", "modelo", alt.Tooltip("aumento:Q", format="+,.2f"), alt.Tooltip("mae:Q", format=",.2f")]
    ).properties(height=alt.Step(13))


def mapa_pares(falhas: pd.DataFrame, modelo: str, idioma="pt", u="", dominio=None):
    """MAE com duas entradas ausentes (fora da diagonal) e com uma (na diagonal)."""
    alt = _alt()
    f = falhas[falhas.modelo == modelo]
    linhas = []
    for _, r in f[f.n_ausentes.isin([1, 2])].groupby(["ausentes", "n_ausentes"]).mae.mean().reset_index().iterrows():
        partes = [p.strip() for p in r.ausentes.split("+")]
        a, b = (partes[0], partes[0]) if len(partes) == 1 else partes[:2]
        linhas += [{"a": a, "b": b, "mae": r.mae}, {"a": b, "b": a, "mae": r.mae}] if a != b else [{"a": a, "b": b, "mae": r.mae}]
    if not linhas:
        return None
    g = pd.DataFrame(linhas).drop_duplicates(["a", "b"])
    ordem = sorted(set(g.a))
    escala = alt.Scale(scheme="oranges", domain=dominio) if dominio else alt.Scale(scheme="oranges")
    base = alt.Chart(g).encode(x=alt.X("a:N", sort=ordem, title=None, axis=alt.Axis(labelAngle=-45, labelLimit=160, labelOverlap=False)),
                               y=alt.Y("b:N", sort=ordem, title=None, axis=alt.Axis(labelLimit=200)))
    calor = base.mark_rect(stroke="white", strokeWidth=1).encode(
        color=alt.Color("mae:Q", scale=escala, legend=alt.Legend(title=f"MAE{u}", orient="right")),
        tooltip=[alt.Tooltip("a:N", title=tr(idioma, "ausente", "missing")),
                 alt.Tooltip("b:N", title=tr(idioma, "ausente", "missing")), alt.Tooltip("mae:Q", format=",.2f")])
    meio = (g.mae.min() + g.mae.max()) / 2 if not dominio else sum(dominio) / 2
    texto = base.mark_text(fontSize=10).encode(text=alt.Text("mae:Q", format=",.1f"),
                                               color=alt.condition(alt.datum.mae > meio, alt.value("white"), alt.value(TINTA)))
    return (calor + texto).properties(width=alt.Step(38), height=alt.Step(30),
                                      title=alt.TitleParams(nome(modelo, idioma), anchor="start", color=TINTA,
                                                            fontSize=13))


# ── Tempo real ──────────────────────────────────────────────────────────────

def pontos_por_quantil(posterior_linha, bordas, medido=None, n=20, idioma="pt", u=""):
    """Gráfico de pontos por quantil (Kay et al., 2016): n pontos, cada um com 1/n de probabilidade."""
    alt = _alt()
    ps = (np.arange(n) + 0.5) / n
    q = np.array([float(M.quantil_posterior(posterior_linha, bordas, p)[0]) for p in ps])
    lo, hi = float(bordas[0]), float(bordas[-1])
    nb = 16
    largura = (hi - lo) / nb or 1.0
    k = np.clip(((q - lo) // largura).astype(int), 0, nb - 1)
    centros = lo + (k + 0.5) * largura
    pilha = pd.Series(k).groupby(k).cumcount().to_numpy() + 1
    g = pd.DataFrame({"x": centros, "y": pilha, "q": q})
    escala_x = alt.Scale(domain=[lo, hi], nice=False)
    pontos = alt.Chart(g).mark_circle(size=110, color="#eda100", stroke="#9c6a00", strokeWidth=0.8, opacity=1).encode(
        x=alt.X("x:Q", scale=escala_x, title=tr(idioma, "valor estimado{u}", "estimated value{u}", u=f" ({u})" if u else "")),
        y=alt.Y("y:Q", scale=alt.Scale(domain=[0, max(6, int(pilha.max()) + 1)]), axis=None),
        tooltip=[alt.Tooltip("q:Q", title=tr(idioma, "quantil", "quantile"), format=",.1f")])
    camadas = [pontos]
    if medido is not None and np.isfinite(medido):
        camadas.append(alt.Chart(pd.DataFrame({"m": [medido]})).mark_rule(color=TINTA, strokeWidth=2).encode(
            x=alt.X("m:Q", scale=escala_x)))
    return alt.layer(*camadas).properties(height=170)


def status_estimativa(sem_suporte: bool, sensores_desligados, largura: float, largura_ref: float) -> str:
    """'sem_suporte', 'atencao' ou 'ok' para a estimativa mais recente."""
    if sem_suporte:
        return "sem_suporte"
    if sensores_desligados or (largura_ref and largura > 1.5 * largura_ref):
        return "atencao"
    return "ok"
