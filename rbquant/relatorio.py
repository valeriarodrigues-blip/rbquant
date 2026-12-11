"""Relatório HTML autocontido dos resultados de uma base.

    python -m rbquant relatorio configs/turbina_gas_uci.yaml            -> resultados_<nome>/relatorio.html
    python -m rbquant relatorio configs/turbina_gas_uci.yaml -o x.html --idioma en

Abre em qualquer navegador, sem Python. Os gráficos usam Vega-Lite carregado de um CDN
(cdn.jsdelivr.net), então a visualização precisa de internet. O relatório contém apenas
métricas agregadas, nunca os dados brutos.
"""
from __future__ import annotations

import datetime as dt
import html
import json

import pandas as pd

from . import graficos as G
from .config import Config
from .pipeline import calibracao_ultima_dobra, contexto_ultima_dobra, tabela_resumo

DOI = "https://doi.org/10.5281/zenodo.25064822"
REPO = "https://github.com/valeriarodrigues-blip/rbquant"

CSS = """
body{margin:0;background:#f2f4f7;color:#14213d;font-family:Archivo,system-ui,-apple-system,'Segoe UI',sans-serif;line-height:1.5}
header{background:#0c1a33;color:#fff;padding:1.4rem 2rem}
header h1{margin:0;font-size:1.6rem;font-weight:700} header p{margin:.3rem 0 0;color:#c9d3e6}
main{max-width:1100px;margin:0 auto;padding:1.5rem 2rem 3rem}
h2{font-size:1.25rem;margin:2.2rem 0 .4rem;color:#0c1a33} p.nota{color:#4a5568;font-size:.92rem;margin:.2rem 0 .8rem}
.cartoes{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));border:1px solid #d6dce6;border-radius:12px;overflow:hidden;background:#fff}
.cartao{padding:1rem 1.2rem;border-right:1px solid #d6dce6} .cartao:last-child{border-right:none}
.cartao .r{color:#4a5568;font-size:.88rem;margin:0} .cartao .v{font-size:1.9rem;font-weight:700;margin:.2rem 0 0}
.cartao .v small{font-size:.9rem;font-weight:500;color:#4a5568;margin-left:.2rem} .cartao .c{color:#4a5568;font-size:.84rem;margin:.3rem 0 0}
.cartao.destaque{box-shadow:inset 4px 0 0 #eda100}
.grade{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:1rem}
.bloco{background:#fff;border:1px solid #d6dce6;border-radius:12px;padding:1rem 1.1rem}
.bloco h3{margin:0 0 .5rem;font-size:1rem}
table{border-collapse:collapse;width:100%;background:#fff;font-size:.92rem;font-variant-numeric:tabular-nums}
th,td{padding:.45rem .6rem;border-bottom:1px solid #e4e8ef;text-align:right} th:first-child,td:first-child{text-align:left}
th{color:#4a5568;font-weight:600;background:#f7f8fa}
.aviso{border-left:4px solid #b7791f;background:#fff8eb;padding:.6rem .9rem;border-radius:6px;font-size:.92rem}
pre{background:#fff;border:1px solid #d6dce6;border-radius:8px;padding:.8rem;overflow:auto;font-size:.82rem}
footer{color:#4a5568;font-size:.85rem;margin-top:2.5rem;border-top:1px solid #d6dce6;padding-top:.8rem}
a{color:#2a78d6}
"""


def _num(x, casas=2):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "–"
    return f"{x:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _tam(b):
    for u, f in (("MB", 1e6), ("kB", 1e3)):
        if b >= f:
            return f"{_num(b / f, 1)} {u}"
    return f"{int(b)} B"


def gerar(cfg: Config, res: dict, idioma: str = "pt", calibrar: bool = True) -> str:
    T = lambda pt, en=None, **k: G.tr(idioma, pt, en, **k)  # noqa: E731
    nm = lambda m: G.nome(m, idioma)  # noqa: E731
    u = f" ({cfg.unidade})" if cfg.unidade else ""
    uu = cfg.unidade or ""
    tb = tabela_resumo(res)
    tq = G.tipo_quantizado(tb.modelo)
    mae = dict(zip(tb.modelo, tb.MAE))
    byt = dict(zip(tb.modelo, tb.bytes))
    graficos, specs = [], {}

    def grafico(chave, chart):
        if chart is None:
            return ""
        specs[chave] = json.loads(G.tema(chart).properties(width="container").to_json())
        graficos.append(chave)
        return f'<div id="{chave}" style="width:100%"></div>'

    # cartões
    cart = [(T("MAE · rede {q}", "MAE · {q} network", q=tq), _num(mae.get(f"RB {tq}")), uu, "", True)]
    if "Regressão linear" in mae:
        cart.append((T("MAE · regressão linear", "MAE · linear regression"), _num(mae["Regressão linear"]), uu, "", False))
    if f"RB {tq}" in byt and "RB float64" in byt:
        cart.append((T("Tabelas em {q}", "Tables in {q}", q=tq), _tam(byt[f"RB {tq}"]), "",
                     T("{x}× menores que em float64", "{x}× smaller than float64",
                       x=_num(byt["RB float64"] / byt[f"RB {tq}"], 1)), False))
    f = res["falhas"]
    if not f.empty and f.n_ausentes.max() > 0:
        n = int(f.n_ausentes.max())
        pior = f[f.n_ausentes == n].groupby(["ausentes", "modelo"]).mae.mean().groupby("modelo").max()
        if f"RB {tq}" in pior and "RL + imputação pela média" in pior:
            cart.append((T("Pior caso com {n} ausente(s)", "Worst case with {n} missing", n=n), _num(pior[f"RB {tq}"]),
                         uu, T("RL com imputação: {v}", "LR with imputation: {v}", v=_num(pior["RL + imputação pela média"])),
                         True))
    cartoes = "".join(
        f'<div class="cartao{" destaque" if d else ""}"><p class="r">{html.escape(r)}</p>'
        f'<p class="v">{v}{f"<small>{html.escape(un)}</small>" if un else ""}</p>'
        + (f'<p class="c">{html.escape(c)}</p>' if c else "") + "</div>" for r, v, un, c, d in cart)

    # tabela
    linhas = "".join(
        f"<tr><td>{html.escape(nm(r.modelo))}</td><td>{_num(r.MAE)} ± {_num(r.MAE_dp)}</td><td>{_num(r.RMSE)}</td>"
        f"<td>{_num(r.MAPE)}</td><td>{_num(r.R2, 3)}</td><td>{_tam(r.bytes)}</td></tr>" for r in tb.itertuples())
    tabela = (f"<table><thead><tr><th>{T('Modelo', 'Model')}</th><th>MAE{u}</th><th>RMSE{u}</th><th>MAPE (%)</th>"
              f"<th>R²</th><th>{T('Tamanho', 'Size')}</th></tr></thead><tbody>{linhas}</tbody></table>")

    # calibração (precisa do modelo gravado e dos dados)
    bloco_cal = ""
    if calibrar and res.get("modelo") is not None:
        try:
            ctx = contexto_ultima_dobra(cfg, res)
            cal = calibracao_ultima_dobra(res["modelo"], ctx["teste"], tipos=("float64", tq))
            bloco_cal = (f'<div class="bloco"><h3>{T("Calibração dos intervalos (última dobra)", "Interval calibration (last fold)")}</h3>'
                         + grafico("g_cal", G.calibracao(cal, idioma))
                         + f'<p class="nota">{T("Pontos abaixo da diagonal: o intervalo cobre menos do que promete.", "Points below the diagonal: the interval covers less than it promises.")}</p></div>')
        except Exception:
            bloco_cal = ""

    # cobertura e amostras sem suporte
    inc = res["incerteza"]
    tab_cob = ""
    if not inc.empty:
        a = inc.groupby(["n_ausentes", "tipo"]).agg(cob=("cobertura_90", "mean"), larg=("largura_media", "mean")).reset_index()
        tab_cob = ("<table><thead><tr><th>" + T("Entradas ausentes", "Missing inputs") + "</th><th>" + T("Formato", "Format")
                   + "</th><th>" + T("Cobertura do intervalo de 90 %", "90 % interval coverage") + "</th><th>"
                   + T("Largura média", "Mean width") + f"{u}</th></tr></thead><tbody>"
                   + "".join(f"<tr><td>{int(r.n_ausentes)}</td><td>{r.tipo}</td><td>{_num(100 * r.cob, 1)} %</td>"
                             f"<td>{_num(r.larg)}</td></tr>" for r in a.itertuples()) + "</tbody></table>")
    ss = (res["resumo"].get("sem_suporte") or {}).get(tq) or {}
    aviso_ss = ""
    if ss.get("fracao_max", 0) > 0:
        aviso_ss = ('<p class="aviso">' + T(
            "No formato {q}, até {p} das amostras de teste ficaram sem suporte (pontuação zero em todos os intervalos, "
            "posterior uniforme) no cenário sem {a}. Isso ocorre quando probabilidades menores que 1/510 são "
            "arredondadas para 0.",
            "In the {q} format, up to {p} of the test samples had no support (zero score in every bin, uniform "
            "posterior) in the scenario without {a}. This happens when probabilities below 1/510 are rounded to 0.",
            q=tq, p=f"{_num(100 * ss['fracao_max'], 1)} %", a=ss.get("ausentes")) + "</p>")

    sub = f[f.n_ausentes.isin([1, 2]) & f.modelo.isin([f"RB {tq}", "RL + imputação pela média"])].groupby(["ausentes", "modelo"]).mae.mean()
    dom = [float(sub.min()), float(sub.max())] if len(sub) else None
    mapas = "".join(
        f'<div class="bloco">{grafico(f"g_mapa{i}", G.mapa_pares(f, m, idioma, u, dominio=dom))}</div>'
        for i, m in enumerate([f"RB {tq}", "RL + imputação pela média"]) if m in set(f.modelo))
    fora = {k: v for k, v in (res["resumo"].get("fora_da_faixa") or {}).items() if v > 0.05}
    aviso_fora = ("" if not fora else '<p class="aviso">' + T(
        "Parte do teste ficou fora da faixa vista no treino (a rede discretizada não extrapola): ",
        "Part of the test data was outside the training range (the discretized network does not extrapolate): ")
        + ", ".join(f"{html.escape(k)} {_num(100 * v, 0)} %" for k, v in fora.items()) + "</p>")

    corpo = f"""
<header><h1>{T("Relatório do rbquant", "rbquant report")} · {html.escape(cfg.nome)}</h1>
<p>{T("Alvo", "Target")}: <b>{html.escape(cfg.alvo)}</b>{"" if (cfg.unidade or "") in cfg.alvo else html.escape(u)} · {res['resumo'].get('dobras', '?')} {T("dobra(s) temporal(is)", "temporal fold(s)")} ·
{T("entradas", "inputs")}: {html.escape(', '.join(res['resumo'].get('entradas', [])))}</p></header>
<main>
<h2>{T("Resumo", "Summary")}</h2><div class="cartoes">{cartoes}</div>{aviso_fora}
<h2>{T("Desempenho com todas as entradas", "Performance with all inputs")}</h2>
<p class="nota">{T("Média nas dobras de teste (validação por origem móvel).", "Mean over test folds (rolling-origin validation).")}</p>
{tabela}
<div class="grade" style="margin-top:1rem">
<div class="bloco"><h3>{T("Erro médio por modelo", "Mean error by model")}</h3>{grafico("g_mae", G.mae_por_modelo(tb, idioma, u))}</div>
<div class="bloco"><h3>{T("Tamanho × erro", "Size vs. error")}</h3>{grafico("g_mem", G.memoria_erro(tb, idioma, u))}
<p class="nota">{T("Losangos: rede bayesiana nos quatro formatos; círculos: linhas de base.", "Diamonds: Bayesian network in the four formats; circles: baselines.")}</p></div>
<div class="bloco"><h3>{T("Erro ao longo do tempo", "Error over time")}</h3>{grafico("g_dobra", G.erro_por_dobra(res["principal"], idioma, u))}</div>
{bloco_cal}
</div>
<h2>{T("Ausência de entradas", "Missing inputs")}</h2>
<p class="nota">{T("A rede marginaliza a entrada ausente; a regressão linear recebe a média do treino no lugar dela.",
                   "The network marginalizes the missing input; linear regression receives the training mean in its place.")}</p>
<div class="bloco">{grafico("g_imp", G.importancia(f, tq, idioma, u))}</div>
<div class="grade" style="margin-top:1rem">{mapas}</div>
<p class="nota">{T("Diagonal: uma entrada ausente; fora dela: o par de entradas ausentes.", "Diagonal: one missing input; off-diagonal: the pair of missing inputs.")}</p>
<h2>{T("Intervalos de predição", "Prediction intervals")}</h2>{tab_cob}{aviso_ss}
<footer>{T("Gerado por", "Generated by")} <a href="{REPO}">rbquant</a> (<a href="{DOI}">DOI</a>) {T("em", "on")} {dt.datetime.now():%d/%m/%Y %H:%M}.
{T("Contém apenas métricas agregadas.", "Contains only aggregated metrics.")}</footer>
</main>"""
    script = ("<script>const specs=" + json.dumps(specs) + ";for(const [id,s] of Object.entries(specs)){vegaEmbed('#'+id,s,"
              "{actions:false,renderer:'svg'});}</script>")
    return f"""<!DOCTYPE html><html lang="{'en' if idioma == 'en' else 'pt-BR'}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>rbquant · {html.escape(cfg.nome)}</title>
<style>{CSS}</style>
<script src="https://cdn.jsdelivr.net/npm/vega@5"></script>
<script src="https://cdn.jsdelivr.net/npm/vega-lite@5"></script>
<script src="https://cdn.jsdelivr.net/npm/vega-embed@6"></script>
</head><body>{corpo}{script}</body></html>"""
