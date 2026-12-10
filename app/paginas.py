"""Páginas do painel do rbquant."""
from __future__ import annotations

import io
import os
import time
from dataclasses import replace

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import arte
import comum as C
import estilo
from i18n import modelo as tm, t
from rbquant import metricas as M
from rbquant.config import modelo_de_config
from rbquant.pipeline import eh_tempo, executar, tabela_resumo

SEM_FALHA = "nenhum"
PAGINA: dict = {}   # preenchido por painel.py com os objetos st.Page (para st.page_link)


def _link(chave, rotulo, icone):
    """Atalho para outra página (só funciona dentro do painel completo)."""
    if chave in PAGINA:
        st.page_link(PAGINA[chave], label=rotulo, icon=icone)
    else:
        st.markdown(f"**{rotulo}**")


# ═════════════════════════════════════════════════════════════════════════════
# Visão geral
# ═════════════════════════════════════════════════════════════════════════════
def inicio():
    st.title(t("Sensor virtual com rede bayesiana quantizada", "Soft sensor with a quantized Bayesian network"))
    texto, figura = st.columns([1, 1.25], gap="large", vertical_alignment="center")
    with texto:
        st.markdown(t("Este painel executa o **rbquant** sobre qualquer base em CSV. Ele treina a rede bayesiana, "
                      "compara os tipos numéricos (float64 → uint8), testa a queda de sensores e simula o "
                      "sensor funcionando em tempo real.",
                      "This dashboard runs **rbquant** on any CSV dataset. It trains the Bayesian network, "
                      "compares numeric formats (float64 → uint8), tests sensor dropouts and simulates the "
                      "soft sensor running in real time."))
        st.markdown(t("**1 · Dados**  \nEscolha a base no topo da página ou crie uma nova a partir de um CSV.",
                      "**1 · Data**  \nChoose a dataset at the top of the page or create a new one from a CSV file."))
        st.markdown(t("**2 · Treinar e avaliar**  \nValidação temporal, escolha dos bins e comparação com outros modelos.",
                      "**2 · Train and evaluate**  \nTemporal validation, bin selection and comparison with other models."))
        st.markdown(t("**3 · Tempo real**  \nReproduz o trecho de teste como se os sinais chegassem da planta. "
                      "Você pode desligar sensores durante a reprodução.",
                      "**3 · Real time**  \nReplays the test period as if the signals were arriving from the plant. "
                      "You can switch sensors off during the replay."))
    cfg = C.cfg_atual()
    res = C.resultados_atuais() if cfg is not None else None
    u = cfg.unidade if cfg else ""
    mae = res["resumo"]["mae_por_modelo"] if res else {}
    tq = next((t for t in ("uint8", "float16", "float32") if f"RB {t}" in mae), "float64")
    b = res["resumo"]["bytes_por_tipo"] if res else {}
    mae_txt = C.num(mae.get(f"RB {tq}")) if mae else ""
    tam_txt = C.tamanho(b.get(f"RB {tq}")) if b else ""
    with figura:
        ent = res["resumo"]["entradas"] if res else []
        if not ent and cfg is not None:
            try:
                ent = C.dados_atuais()[1]
            except Exception:
                ent = []
        svg = arte.generico(ent, cfg.alvo if cfg else t("alvo", "target"), mae_txt, tam_txt, u)
        st.markdown('<div class="painel-figura">' + svg + "</div>", unsafe_allow_html=True)
    if cfg is None:
        st.info(t("Escolha uma base no topo da página para começar.", "Choose a dataset at the top of the page to start."))
        return
    st.divider()
    st.subheader(t("Base: {n}", "Dataset: {n}", n=cfg.nome))
    if res is None:
        st.info(t("Ainda não há resultados para esta base. Vá em **Treinar e avaliar** e clique em *Executar*.",
                  "There are no results for this dataset yet. Go to **Train and evaluate** and click *Run*."))
        return
    itens = [(t("Erro médio (MAE) · RB {q}", "Mean error (MAE) · BN {q}", q=tq), C.num(mae.get(f"RB {tq}")), u, "", True)]
    if "Regressão linear" in mae:
        itens.append((t("MAE · regressão linear", "MAE · linear regression"), C.num(mae["Regressão linear"]), u, "", False))
    if f"RB {tq}" in b and "RB float64" in b:
        itens.append((t("Tamanho das tabelas · {q}", "Table size · {q}", q=tq), C.tamanho(b[f"RB {tq}"]), "",
                      t("{x}× menor que float64", "{x}× smaller than float64", x=C.num(b['RB float64'] / b[f'RB {tq}'], 1)),
                      False))
    f = res["falhas"]
    if not f.empty and f.n_ausentes.max() > 0:
        n = int(f.n_ausentes.max())
        pior = f[f.n_ausentes == n].groupby(["ausentes", "modelo"]).mae.mean().groupby("modelo").max()
        if f"RB {tq}" in pior and "RL + imputação pela média" in pior:
            itens.append((t("Pior caso com {n} sensor(es) ausente(s)", "Worst case with {n} missing sensor(s)", n=n),
                          C.num(pior[f"RB {tq}"]), u,
                          t("RL com imputação: {v} {u}", "LR with imputation: {v} {u}",
                            v=C.num(pior['RL + imputação pela média']), u=u), True))
    estilo.leituras(itens)
    origem = st.session_state.get("res_origem", "memória")
    st.caption(t("Resultados {o} `{p}` · {d} dobra(s) temporal(is).", "Results {o} `{p}` · {d} temporal fold(s).",
                 o=t("lidos de", "read from") if origem == "disco" else t("gravados em", "saved to"),
                 p=cfg.pasta_saida, d=res['resumo'].get('dobras', '?')))


# ═════════════════════════════════════════════════════════════════════════════
# Dados
# ═════════════════════════════════════════════════════════════════════════════
def _sniff(texto: str):
    import csv
    try:
        sep = csv.Sniffer().sniff(texto[:20000], delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    linhas = texto[:20000].splitlines()[1:50]
    dec = "," if sep != "," and any("," in l for l in linhas) else "."
    return sep, dec


def dados():
    st.title(t("Dados", "Data"))
    if "msg_nova_base" in st.session_state:
        nome = st.session_state.pop("msg_nova_base")
        st.success(t("Base **{n}** criada e selecionada no topo da página (`configs/{n}.yaml`). Próximo passo: treinar.",
                     "Dataset **{n}** created and selected at the top of the page (`configs/{n}.yaml`). Next step: train.",
                     n=nome), icon=":material/check_circle:")
        _link("treinar", t("Treinar esta base", "Train this dataset"), ":material/model_training:")
    aba_atual, aba_nova = st.tabs([t("Base atual", "Current dataset"), t("Nova base a partir de CSV", "New dataset from CSV")])
    with aba_nova:
        _nova_base()
    with aba_atual:
        cfg = C.cfg_atual()
        if cfg is None:
            st.info(t("Nenhuma base escolhida.", "No dataset selected."))
            return
        try:
            df, V, rel = C.dados_atuais()
        except Exception as e:
            st.error(str(e))
            return
        y = df[cfg.alvo]
        u = C.rotulo_unidade(cfg)
        k = st.columns(4)
        k[0].metric(t("Linhas usadas", "Rows used"), C.num(rel["linhas_usadas"], 0),
                    t("{n} removidas (vazias)", "{n} removed (empty)", n=rel['linhas_removidas'])
                    if rel["linhas_removidas"] else None, delta_color="off", delta_arrow="off")
        k[1].metric(t("Entradas", "Inputs"), len(V))
        k[2].metric(t("Média do alvo{u}", "Target mean{u}", u=u), C.num(y.mean()))
        k[3].metric(t("Desvio-padrão do alvo{u}", "Target std. dev.{u}", u=u), C.num(y.std()))

        passo = max(1, len(df) // 1200)
        amostra = df.iloc[::passo].reset_index().rename(columns={"index": "amostra"})
        st.markdown(t("**Série do alvo** · `{a}`", "**Target series** · `{a}`", a=cfg.alvo)
                    + (t("  (1 ponto a cada {p} amostras)", "  (1 point every {p} samples)", p=passo) if passo > 1 else ""))
        st.altair_chart(_serie(amostra, cfg.alvo, C.COR["RB float64"], f"{cfg.alvo}{u}"), width="stretch")
        ent = st.selectbox(t("Ver também a entrada", "Also show input"), V, index=0)
        st.altair_chart(_serie(amostra, ent, C.TINTA2, ent, altura=150), width="stretch")

        st.markdown(t("**Correlação de cada entrada com o alvo** (no conjunto inteiro)",
                      "**Correlation of each input with the target** (whole dataset)"))
        corr = _correlacoes(cfg.origem, df, V, cfg.alvo)
        longo = corr.melt("entrada", var_name="medida", value_name="correlação")
        graf = alt.Chart(longo).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("correlação:Q", scale=alt.Scale(domain=[-1, 1]), title=t("correlação com o alvo", "correlation with target")),
            y=alt.Y("entrada:N", sort=V, title=None, scale=alt.Scale(paddingInner=0.35)),
            yOffset=alt.YOffset("medida:N", scale=alt.Scale(paddingInner=0.1)),
            color=alt.Color("medida:N", scale=alt.Scale(domain=["Pearson", "Spearman"],
                                                        range=["#2a78d6", "#eb6834"]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["entrada", "medida", alt.Tooltip("correlação:Q", format=".3f")],
        ).properties(height=max(140, 48 * len(V)))
        st.altair_chart(graf, width="stretch")
        with st.expander(t("Primeiras linhas da base preparada", "First rows of the prepared dataset")):
            st.dataframe(df.head(200), width="stretch")


def _serie(d, col, cor, titulo, altura=220):
    """Linha simples (leve para o navegador): sem camada de seleção por proximidade."""
    return alt.Chart(d).mark_line(strokeWidth=1.5, color=cor).encode(
        x=alt.X("amostra:Q", title=t("amostra (ordem temporal)", "sample (time order)"), axis=alt.Axis(format="d"),
                scale=alt.Scale(domain=[float(d["amostra"].min()), float(d["amostra"].max())], nice=False)),
        y=alt.Y(f"{col}:Q", title=titulo, scale=alt.Scale(zero=False), axis=alt.Axis(format="~r")),
        tooltip=[alt.Tooltip("amostra:Q", title=t("amostra", "sample")), alt.Tooltip(f"{col}:Q", format=",.3f")],
    ).properties(height=altura)


@st.cache_data(show_spinner=False)
def _correlacoes(chave, df, V, alvo):
    y = df[alvo]
    return pd.DataFrame({"entrada": V, "Pearson": [df[v].corr(y) for v in V],
                         "Spearman": [df[v].corr(y, method="spearman") for v in V]})


def _nova_base():
    st.markdown(t("Crie uma configuração para **qualquer CSV**: uma linha por instante, em ordem temporal, "
                  "com colunas numéricas. Uma das colunas é o alvo que o sensor virtual vai estimar.",
                  "Create a configuration for **any CSV**: one row per time instant, in time order, with "
                  "numeric columns. One of the columns is the target the soft sensor will estimate."))
    origem = st.radio(t("De onde vem o CSV?", "Where does the CSV come from?"), ["upload", "caminho"], horizontal=True,
                      format_func=lambda o: {"upload": t("Enviar arquivo", "Upload file"),
                                             "caminho": t("Caminho no computador", "Path on this computer")}[o])
    texto, caminho_csv = None, None
    if origem == "upload":
        arq = st.file_uploader(t("Arquivo CSV", "CSV file"), type=["csv", "txt"])
        if arq is not None:
            bruto = arq.getvalue()
            texto = bruto.decode("utf-8", errors="replace")
            pasta = os.path.join(C.RAIZ, "dados")
            os.makedirs(pasta, exist_ok=True)
            caminho_csv = os.path.join(pasta, os.path.basename(arq.name))
            with open(caminho_csv, "wb") as f:
                f.write(bruto)
            st.caption(t("Copiado para `{p}` (fica só no seu computador; a pasta `dados/` não vai para o Git).",
                         "Copied to `{p}` (stays on this computer; the `dados/` folder is not committed to Git).", p=caminho_csv))
    else:
        caminho_csv = st.text_input(t("Caminho completo do CSV", "Full path of the CSV"), placeholder=r"C:\Users\...\minha_base.csv").strip().strip('"')
        if caminho_csv and os.path.exists(caminho_csv):
            with open(caminho_csv, encoding="utf-8", errors="replace") as f:
                texto = f.read(200000)
        elif caminho_csv:
            st.error(t("Arquivo não encontrado.", "File not found."))
    if not texto:
        return
    sep0, dec0 = _sniff(texto)
    c = st.columns(2)
    sep = c[0].selectbox(t("Separador", "Column separator"), [",", ";", "\t", "|"], index=[",", ";", "\t", "|"].index(sep0),
                         format_func=lambda s: {"\t": t("tabulação", "tab")}.get(s, s))
    dec = c[1].selectbox(t("Separador decimal", "Decimal mark"), [".", ","], index=[".", ","].index(dec0))
    try:
        prev = pd.read_csv(io.StringIO(texto), sep=sep, decimal=dec, nrows=500)
    except Exception as e:
        st.error(t("Não consegui ler o CSV com essas opções: {e}", "Could not read the CSV with these options: {e}", e=e))
        return
    st.dataframe(prev.head(8), width="stretch")
    numericas = [col for col in prev.columns if pd.api.types.is_numeric_dtype(prev[col])]
    if len(numericas) < 2:
        st.warning(t("Encontrei menos de duas colunas numéricas. Confira o separador e o decimal.",
                     "Found fewer than two numeric columns. Check the separator and decimal mark."))
        return
    with st.form("nova_base"):
        nome = st.text_input(t("Nome da base (vira o nome da pasta de resultados)", "Dataset name (becomes the results folder name)"),
                             value="".join(ch for ch in os.path.splitext(os.path.basename(caminho_csv))[0]
                                           if ch.isalnum() or ch in "_-") or "base")
        alvo = st.selectbox(t("Coluna-alvo (o que o sensor estima)", "Target column (what the sensor estimates)"),
                            numericas, index=len(numericas) - 1)
        opcoes_t = ["(nenhuma)"] + [c for c in prev.columns if c not in numericas] + list(numericas)
        detectada = next((c for c in prev.columns if c not in numericas and eh_tempo(prev[c])), None)
        tempo = st.selectbox(t("Coluna de tempo (opcional; os dados são ordenados por ela)",
                               "Time column (optional; data are sorted by it)"), opcoes_t,
                             index=opcoes_t.index(detectada) if detectada else 0,
                             format_func=lambda c: t("(nenhuma)", "(none)") if c == "(nenhuma)" else c)
        entradas = st.multiselect(t("Entradas (padrão: todas as numéricas, menos o alvo)",
                                    "Inputs (default: all numeric columns except the target)"),
                                  [c for c in numericas if c != alvo],
                                  default=[c for c in numericas if c != alvo])
        unidade = st.text_input(t("Unidade do alvo (opcional, só para rótulos)", "Target unit (optional, labels only)"), value="")
        ok = st.form_submit_button(t("Criar configuração", "Create configuration"), type="primary")
    if ok:
        if not entradas:
            st.error(t("Escolha ao menos uma entrada.", "Choose at least one input."))
            return
        destino = os.path.join(C.CONFIGS, f"{nome}.yaml")
        if os.path.exists(destino):
            st.error(t("Já existe `configs/{n}.yaml`. Escolha outro nome.", "`configs/{n}.yaml` already exists. Choose another name.", n=nome))
            return
        rel = os.path.relpath(caminho_csv, C.CONFIGS)
        try:
            cfg = modelo_de_config(rel, alvo, nome, separador=sep, decimal=dec,
                                   entradas=[e for e in entradas if e != alvo], unidade=unidade,
                                   coluna_tempo=None if tempo == "(nenhuma)" else tempo)
        except ValueError as e:
            st.error(str(e))
            return
        os.makedirs(C.CONFIGS, exist_ok=True)
        cfg.salvar(destino)
        st.session_state["base_pendente"] = nome          # o seletor do topo passa para a base nova
        st.session_state["msg_nova_base"] = nome
        st.rerun()


# ═════════════════════════════════════════════════════════════════════════════
# Treinar e avaliar
# ═════════════════════════════════════════════════════════════════════════════
def treinar():
    cfg = C.exigir_base()
    st.title(t("Treinar e avaliar", "Train and evaluate"))
    modo = st.radio(t("Modo", "Mode"), ["Rápido", "Completo"], horizontal=True,
                    format_func=lambda m: {"Rápido": t("Rápido", "Quick"),
                                           "Completo": t("Completo (como no artigo)", "Full (as in the paper)")}[m],
                    help=t("Rápido: uma divisão temporal 80/20, bins fixos e só a regressão linear como "
                           "comparação, em segundos ou poucos minutos. Completo: validação por origem móvel, "
                           "escolha dos bins por validação interna e todas as comparações.",
                           "Quick: one 80/20 temporal split, fixed bins and only linear regression for "
                           "comparison, in seconds or a few minutes. Full: rolling-origin validation, bin "
                           "selection by internal validation and all comparisons."))
    with st.expander(t("Opções", "Options"), expanded=False):
        c = st.columns(3)
        if modo == "Rápido":
            meio = lambda g: g[len(g) // 2]
            bi = c[0].number_input(t("Bins das entradas", "Input bins"), 2, 30, meio(cfg.grade_entrada))
            by = c[1].number_input(t("Bins do alvo", "Target bins"), 2, 30, meio(cfg.grade_alvo))
            dob, frac = 1, 0.8
        else:
            auto = c[0].checkbox(t("Escolher bins automaticamente", "Select bins automatically"), True,
                                 help=t("Grade da configuração: entradas {a} × alvo {b}",
                                        "Configuration grid: inputs {a} × target {b}", a=cfg.grade_entrada, b=cfg.grade_alvo))
            bi = cfg.grade_entrada if auto else c[0].number_input(t("Bins das entradas", "Input bins"), 2, 30, cfg.grade_entrada[0])
            by = cfg.grade_alvo if auto else c[0].number_input(t("Bins do alvo", "Target bins"), 2, 30, cfg.grade_alvo[0])
            dob = c[1].number_input(t("Dobras temporais", "Temporal folds"), 1, 10, int(cfg.validacao.get("dobras", 5)))
            frac = float(cfg.validacao.get("frac_treino_inicial", .5))
        pais = c[1].number_input(t("Máximo de pais por nó", "Maximum parents per node"), 1, 6, int(cfg.max_pais))
        fmax = c[2].number_input(t("Testar queda de até N sensores", "Test dropout of up to N sensors"), 0, 3,
                                 int(min(cfg.falhas_max, 1 if modo == "Rápido" else 2)))
        bases = c[2].multiselect(t("Comparar com", "Compare with"), ["regressao_linear", "floresta", "mlp"],
                                 default=["regressao_linear"] if modo == "Rápido" else cfg.linhas_de_base,
                                 format_func={"regressao_linear": t("Regressão linear", "Linear regression"),
                                              "floresta": t("Floresta aleatória", "Random forest"), "mlp": "MLP"}.get)
    cfg_exec = replace(cfg, validacao={**cfg.validacao, "dobras": int(dob), "frac_treino_inicial": frac},
                       bins_entrada=bi, bins_alvo=by, max_pais=int(pais), falhas_max=int(fmax),
                       linhas_de_base=bases or ["regressao_linear"],
                       saida=cfg.saida if modo != "Rápido" else cfg.pasta_saida + "_rapido")
    pronto = True
    if modo != "Rápido":
        pronto = C.antes_de_executar("prep_treinar", t("alguns minutos, conforme o tamanho da base",
                                                       "a few minutes, depending on the dataset size"))
    if st.button(t("Executar", "Run"), type="primary", disabled=not pronto,
                 help=None if pronto else t("Marque os itens de preparo acima.", "Tick the preparation items above.")):
        barra = st.progress(0.0, text=t("Começando…", "Starting…"))
        t0 = time.time()
        try:
            with C.manter_acordado():
                res = executar(cfg_exec, progresso=lambda f, m: barra.progress(f, text=m))
        except Exception as e:
            barra.empty()
            st.error(t("Falhou: {e}", "Failed: {e}", e=e))
            return
        st.session_state["res"] = res
        st.session_state["res_origem"] = "memória"
        st.session_state.pop("rt", None)
        st.success(t("Concluído em {s} s. Resultados gravados em `{p}`.", "Done in {s} s. Results saved to `{p}`.",
                     s=C.num(time.time() - t0, 0), p=cfg_exec.pasta_saida))

    res = C.resultados_atuais()
    if res is None:
        st.info(t("Clique em **Executar**. No modo completo, bases grandes levam alguns minutos.",
                  "Click **Run**. In full mode, large datasets take a few minutes."))
        return
    _mostrar_resultados(cfg, res)


def _mostrar_resultados(cfg, res):
    u = C.rotulo_unidade(cfg)
    p = res["principal"]
    tb = tabela_resumo(res)
    fora = {k: v for k, v in (res["resumo"].get("fora_da_faixa") or {}).items() if v > 0.05}
    if fora:
        st.warning(t("Parte do teste está **fora da faixa vista no treino**: ", "Part of the test data is **outside the range seen in training**: ")
                   + ", ".join(t("`{k}` ({v} % das amostras, pior dobra)", "`{k}` ({v} % of samples, worst fold)",
                                 k=k, v=C.num(100 * v, 0)) for k, v in fora.items())
                   + t(". A rede discretizada não extrapola: nesses trechos ela usa o bin da ponta, e o erro cresce. "
                       "Mais dados de treino cobrindo essas condições resolvem.",
                       ". The discretized network does not extrapolate: there it uses the edge bin, and the error grows. "
                       "More training data covering these conditions solves it."), icon="⚠️")
    st.subheader(t("Resultado (média nas dobras de teste)", "Results (mean over test folds)"))
    tab = pd.DataFrame({t("Modelo", "Model"): tb.modelo.map(tm),
                        f"MAE{u}": [f"{C.num(a)} ± {C.num(b)}" if not np.isnan(b) else C.num(a) for a, b in zip(tb.MAE, tb.MAE_dp)],
                        f"RMSE{u}": tb.RMSE.map(C.num), "MAPE (%)": tb.MAPE.map(lambda x: C.num(x, 2)),
                        "R²": tb.R2.map(lambda x: C.num(x, 3)), t("Tamanho", "Size"): tb.bytes.map(C.tamanho)})
    st.dataframe(tab, hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(t("**Erro médio por modelo**{u}", "**Mean error by model**{u}", u=u))
        g = tb[["modelo", "MAE"]].copy()
        g["modelo"] = g.modelo.map(tm)
        barras = alt.Chart(g).encode(
            y=alt.Y("modelo:N", sort=list(g.modelo), title=None),
            x=alt.X("MAE:Q", title=f"MAE{u}"),
            tooltip=["modelo", alt.Tooltip("MAE:Q", format=",.2f")])
        st.altair_chart((barras.mark_bar(cornerRadiusEnd=4, height=16).encode(
            color=alt.Color("modelo:N", scale=C.escala_cor(g.modelo), legend=None))
            + barras.mark_text(align="left", dx=4, color=C.TINTA2).encode(text=alt.Text("MAE:Q", format=",.1f")))
            .properties(height=36 * len(g) + 20), width="stretch")
    with c2:
        rb = tb[tb.modelo.str.startswith("RB ")][["modelo", "bytes"]].copy()
        tem_int8 = "RB uint8" in set(rb.modelo)
        rb["modelo"] = rb.modelo.map(tm)
        st.markdown(t("**Tamanho das tabelas da rede**", "**Size of the network tables**"))
        rb["rótulo"] = rb.bytes.map(C.tamanho)
        b2 = alt.Chart(rb).encode(y=alt.Y("modelo:N", sort=list(rb.modelo), title=None),
                                  x=alt.X("bytes:Q", title="bytes", axis=alt.Axis(format="~s")),
                                  tooltip=["modelo", "rótulo"])
        st.altair_chart((b2.mark_bar(cornerRadiusEnd=4, height=16).encode(
            color=alt.Color("modelo:N", scale=C.escala_cor(rb.modelo), legend=None))
            + b2.mark_text(align="left", dx=4, color=C.TINTA2).encode(text="rótulo:N"))
            .properties(height=36 * len(rb) + 20), width="stretch")
        if tem_int8:
            dif = p[p.modelo == "RB uint8"]
            st.caption(t("uint8 × float64: diferença média de {m}{u} nas estimativas (máx. {x}).",
                         "uint8 vs float64: mean difference of {m}{u} in the estimates (max. {x}).",
                         m=C.num(dif.dif_media_f64.mean(), 2), u=u, x=C.num(dif.dif_max_f64.max(), 2)))

    modelo = res.get("modelo")
    if modelo is not None:
        st.markdown(t("**Rede aprendida na última dobra** · bins {a} (entradas) / {b} (alvo) · {n} arestas",
                      "**Network learned in the last fold** · bins {a} (inputs) / {b} (target) · {n} edges",
                      a=modelo.bins_entrada, b=modelo.bins_alvo, n=len(modelo.arestas())))
        try:
            st.graphviz_chart(modelo.dot(), width="content")
        except Exception:
            st.write(", ".join(f"{a} → {b}" for a, b in modelo.arestas()))
    with st.expander(t("Detalhes por dobra", "Details per fold")):
        st.dataframe(p, hide_index=True, width="stretch")
        st.markdown(t("Escolha dos bins (validação interna)", "Bin selection (internal validation)"))
        st.dataframe(res["selecao"], hide_index=True, width="stretch")
    with st.expander(t("Baixar resultados (CSV)", "Download results (CSV)")):
        for nome in ("principal", "falhas", "incerteza", "selecao"):
            st.download_button(f"{nome}.csv", res[nome].to_csv(index=False).encode("utf-8"),
                               file_name=f"{cfg.nome}_{nome}.csv", mime="text/csv", key=f"dl_{nome}")


# ═════════════════════════════════════════════════════════════════════════════
# Queda de sensores
# ═════════════════════════════════════════════════════════════════════════════
def _tipo_quant(res):
    nomes = set(res["principal"].modelo)
    return next((t for t in ("uint8", "float16", "float32") if f"RB {t}" in nomes), "float64")


def falhas():
    cfg = C.exigir_base()
    st.title(t("Queda de sensores", "Sensor dropouts"))
    res = C.resultados_atuais()
    if res is None or res["falhas"].empty:
        st.info(t("Execute **Treinar e avaliar** primeiro.", "Run **Train and evaluate** first."))
        return
    u = C.rotulo_unidade(cfg)
    tq = _tipo_quant(res)
    f = res["falhas"]
    g = f.groupby(["n_ausentes", "ausentes", "modelo"]).mae.mean().reset_index()
    linhas = []
    for _, r in g[g.n_ausentes <= 1].iterrows():
        linhas.append({"cenário": t("todos os sinais", "all signals") if r.ausentes == SEM_FALHA
                       else t("sem {a}", "without {a}", a=r.ausentes),
                       "modelo": r.modelo, "MAE": r.mae})
    for n in sorted(g.n_ausentes.unique()):
        if n < 2:
            continue
        s = g[g.n_ausentes == n]
        for m, sub in s.groupby("modelo"):
            linhas.append({"cenário": t("{n} ausentes (média)", "{n} missing (mean)", n=n), "modelo": m, "MAE": sub.mae.mean()})
            linhas.append({"cenário": t("{n} ausentes (pior caso)", "{n} missing (worst case)", n=n), "modelo": m, "MAE": sub.mae.max()})
    d = pd.DataFrame(linhas)
    modelos = [m for m in (f"RB {tq}", "Banco de RLs", "RL + imputação pela média") if m in set(d.modelo)]
    d = d[d.modelo.isin(modelos)].copy()
    d["modelo"] = d.modelo.map(tm)
    modelos = [tm(m) for m in modelos]
    ordem = list(dict.fromkeys(d["cenário"]))
    st.markdown(t("**Erro médio quando sensores somem** (média das dobras){u}. A rede marginaliza o sinal "
                  "ausente; a regressão linear recebe a média do treino no lugar dele; o banco de RLs é um "
                  "oráculo com um modelo retreinado para cada combinação de sensores.",
                  "**Mean error when sensors drop out** (mean over folds){u}. The network marginalizes the "
                  "missing signal; linear regression receives the training mean in its place; the LR bank is "
                  "an oracle with one model retrained for each combination of sensors.", u=u))
    faixa = d.groupby("cenário").MAE.agg(["min", "max"]).reset_index()
    regua = alt.Chart(faixa).mark_rule(color=C.GRADE, strokeWidth=3).encode(
        y=alt.Y("cenário:N", sort=ordem, title=None, axis=alt.Axis(labelLimit=260)), x="min:Q", x2="max:Q")
    pontos = alt.Chart(d).mark_point(filled=True, size=110, stroke="white", strokeWidth=1).encode(
        y=alt.Y("cenário:N", sort=ordem, title=None),
        x=alt.X("MAE:Q", scale=alt.Scale(type="log", domain=[d.MAE.min() * 0.85, d.MAE.max() * 1.15], nice=False),
                title=t("MAE{u}, escala log", "MAE{u}, log scale", u=u), axis=alt.Axis(format="~g")),
        color=alt.Color("modelo:N", scale=C.escala_cor(modelos), legend=alt.Legend(orient="top", title=None)),
        shape=alt.Shape("modelo:N", scale=alt.Scale(domain=modelos, range=["diamond", "circle", "square"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["cenário", "modelo", alt.Tooltip("MAE:Q", format=",.1f")])
    st.altair_chart((regua + pontos).properties(height=40 * len(ordem) + 50), width="stretch")

    inc = res["incerteza"]
    if not inc.empty:
        st.markdown(t("**Intervalo de 90 % da rede**: em quantos % das amostras o valor real caiu dentro do intervalo",
                      "**Network 90 % interval**: share of samples whose true value fell inside the interval"))
        a = inc.groupby(["n_ausentes", "tipo"]).agg(cob=("cobertura_90", "mean"), mn=("cobertura_90", "min"),
                                                    mx=("cobertura_90", "max"), larg=("largura_media", "mean")).reset_index()
        st.dataframe(pd.DataFrame({t("Sensores ausentes", "Missing sensors"): a.n_ausentes, t("Tipo", "Format"): a.tipo,
                                   t("Cobertura média", "Mean coverage"): a.cob.map(lambda x: f"{C.num(100 * x)} %"),
                                   t("Faixa", "Range"): [f"{C.num(100 * x)}–{C.num(100 * y)} %" for x, y in zip(a.mn, a.mx)],
                                   t("Largura média{u}", "Mean width{u}", u=u): a.larg.map(C.num)}),
                     hide_index=True, width="stretch")
        if "sem_suporte" in inc:
            ss = inc.groupby(["tipo", "ausentes"]).sem_suporte.mean().reset_index()
            ss = ss[ss.sem_suporte > 0].sort_values("sem_suporte", ascending=False)
            if ss.empty:
                st.caption(t("Nenhuma amostra ficou sem suporte (pontuação zero em todos os intervalos) em nenhum cenário.",
                             "No sample was left without support (zero score in every bin) in any scenario."))
            else:
                r = ss.iloc[0]
                st.caption(t("**Amostras sem suporte:** em {n} cenário(s), algumas amostras tiveram pontuação zero em todos "
                             "os intervalos e receberam posterior uniforme. Pior caso: {p} das amostras ({tipo}, sem {a}). "
                             "No formato uint8 isso ocorre quando probabilidades menores que 1/510 são arredondadas para 0.",
                             "**Samples without support:** in {n} scenario(s), some samples got zero score in every bin and "
                             "received a uniform posterior. Worst case: {p} of the samples ({tipo}, without {a}). In the "
                             "uint8 format this happens when probabilities below 1/510 are rounded to 0.",
                             n=len(ss), p=f"{C.num(100 * r.sem_suporte)} %", tipo=r.tipo,
                             a=t("nenhum sensor ausente", "no missing sensor") if r.ausentes == SEM_FALHA else r.ausentes))

    st.divider()
    st.subheader(t("Teste agora", "Try it now"))
    ctx = _contexto_ultima_dobra(cfg, res)
    if ctx is None:
        return
    escolha = st.pills(t("Sensores com falha", "Faulty sensors"), ctx["entradas"], selection_mode="multi", key="falha_teste")
    pres = [e for e in ctx["entradas"] if e not in (escolha or [])]
    if not pres:
        st.warning(t("Deixe ao menos um sensor funcionando.", "Keep at least one sensor working."))
        return
    te, y = ctx["teste"], ctx["teste"][cfg.alvo].to_numpy()
    r = ctx["modelo"].estimar(te, pres, tq)
    Xi = te[ctx["entradas"]].copy()
    for e in escolha or []:
        Xi[e] = ctx["medias"][e]
    lr_imp = ctx["lr"].predict(Xi)
    from sklearn.linear_model import LinearRegression
    lr_banco = LinearRegression().fit(ctx["treino"][pres], ctx["treino"][cfg.alvo]).predict(te[pres])
    k = st.columns(4)
    k[0].metric(tm(f"RB {tq}"), f"{C.num(M.regressao(y, r['estimativa'])['mae'])} {cfg.unidade}")
    k[1].metric(t("RL + imputação", "LR + imputation"), f"{C.num(M.regressao(y, lr_imp)['mae'])} {cfg.unidade}")
    k[2].metric(t("Banco de RLs (retreinada)", "LR bank (retrained)"), f"{C.num(M.regressao(y, lr_banco)['mae'])} {cfg.unidade}")
    k[3].metric(t("Cobertura do intervalo de 90 %", "90 % interval coverage"),
                f"{C.num(100 * np.mean((y >= r['inferior']) & (y <= r['superior'])))} %")
    st.caption(t("MAE no bloco de teste da última dobra ({n} amostras), com a rede da última dobra.",
                 "MAE on the last fold's test block ({n} samples), with the last fold's network.", n=len(te)))


def _contexto_ultima_dobra(cfg, res):
    """Rede, dados de treino/teste e regressão linear da última dobra (para testes e tempo real)."""
    if res.get("modelo") is None:
        st.info(t("O modelo da última dobra não está disponível. Execute **Treinar e avaliar** de novo.",
                  "The last fold's model is not available. Run **Train and evaluate** again."))
        return None
    chave = (cfg.origem, res["resumo"].get("duracao_s"), res["resumo"]["ultima_dobra"]["teste_inicio"])
    cache = st.session_state.get("ctx")
    if cache and cache["chave"] == chave:
        return cache
    df, V, _ = C.dados_atuais() if "dados" not in res else (res["dados"], res["modelo"].entradas, None)
    ud = res["resumo"]["ultima_dobra"]
    gap = int(cfg.validacao.get("intervalo", 10))
    treino = df.iloc[: max(1, ud["teste_inicio"] - gap)]
    teste = df.iloc[ud["teste_inicio"]: ud["teste_fim"]]
    from sklearn.linear_model import LinearRegression
    ent = res["modelo"].entradas
    lr = LinearRegression().fit(treino[ent], treino[cfg.alvo])
    ctx = {"chave": chave, "modelo": res["modelo"], "treino": treino, "teste": teste, "entradas": ent,
           "lr": lr, "medias": treino[ent].mean()}
    st.session_state["ctx"] = ctx
    return ctx


# ═════════════════════════════════════════════════════════════════════════════
# Tempo real
# ═════════════════════════════════════════════════════════════════════════════
def tempo_real():
    cfg = C.exigir_base()
    st.title(t("Tempo real", "Real time"))
    res = C.resultados_atuais()
    if res is None:
        st.info(t("Execute **Treinar e avaliar** primeiro (o modo rápido basta).", "Run **Train and evaluate** first (quick mode is enough)."))
        return
    ctx = _contexto_ultima_dobra(cfg, res)
    if ctx is None:
        return
    tq = _tipo_quant(res)
    st.markdown(t("Reproduz o trecho de teste ({n} amostras) **como se os sinais chegassem da planta**. "
                  "A cada atualização, a rede **{q}** estima o alvo só com os sensores que estão funcionando. "
                  "Desligue sensores durante a reprodução e compare com a regressão linear com imputação pela média.",
                  "Replays the test period ({n} samples) **as if the signals were arriving from the plant**. "
                  "At each update, the **{q}** network estimates the target using only the sensors that are working. "
                  "Switch sensors off during the replay and compare with linear regression with mean imputation.",
                  n=len(ctx['teste']), q=tq))
    rt = st.session_state.setdefault("rt", {"pos": 0, "rodando": False, "hist": []})
    c = st.columns([1, 1, 1, 2, 2])
    if c[0].button(t("Iniciar", "Start"), icon=":material/play_arrow:", type="primary", width="stretch",
                   disabled=rt["rodando"], key="rt_iniciar"):
        rt["rodando"] = True
    if c[1].button(t("Pausar", "Pause"), icon=":material/pause:", width="stretch", disabled=not rt["rodando"], key="rt_pausar"):
        rt["rodando"] = False
    if c[2].button(t("Reiniciar", "Restart"), icon=":material/replay:", width="stretch", key="rt_reiniciar"):
        rt.update(pos=0, rodando=False, hist=[])
    c[3].select_slider(t("Amostras por atualização", "Samples per update"), [1, 2, 5, 10, 20, 60], value=5, key="rt_passo",
                       help=t("O painel atualiza 1 vez por segundo.", "The dashboard updates once per second."))
    c[4].select_slider(t("Janela no gráfico (amostras)", "Chart window (samples)"), [120, 300, 600, 1200], value=300, key="rt_janela")
    st.pills(t("Sensores com falha (clique para desligar ou religar)", "Faulty sensors (click to switch off or on)"),
             ctx["entradas"], selection_mode="multi", key="rt_falhas")
    _quadro_tempo_real(cfg, ctx, tq)


@st.fragment(run_every=1.0)
def _quadro_tempo_real(cfg, ctx, tq):
    rt = st.session_state["rt"]
    falhas_atuais = list(st.session_state.get("rt_falhas") or [])
    pres = [e for e in ctx["entradas"] if e not in falhas_atuais]
    te = ctx["teste"]
    if rt["rodando"] and rt["pos"] < len(te):
        if not pres:
            rt["rodando"] = False
            st.warning(t("Todos os sensores estão desligados; religue ao menos um.", "All sensors are off; switch at least one back on."))
        else:
            k = int(st.session_state.get("rt_passo", 5))
            bloco = te.iloc[rt["pos"]: rt["pos"] + k]
            r = ctx["modelo"].estimar(bloco, pres, tq)
            Xi = bloco[ctx["entradas"]].copy()
            for e in falhas_atuais:
                Xi[e] = ctx["medias"][e]
            lr = ctx["lr"].predict(Xi)
            for i in range(len(bloco)):
                rt["hist"].append({"t": rt["pos"] + i, "Medido": float(bloco[cfg.alvo].iloc[i]),
                                   f"RB {tq}": float(r["estimativa"][i]), "inf": float(r["inferior"][i]),
                                   "sup": float(r["superior"][i]), "RL + imputação pela média": float(lr[i]),
                                   "falhas": ", ".join(falhas_atuais)})
            rt["pos"] += len(bloco)
            rt["hist"] = rt["hist"][-3600:]
    if rt["pos"] >= len(te):
        rt["rodando"] = False
        st.success(t("Fim do trecho de teste. Clique em **Reiniciar** para recomeçar.", "End of the test period. Click **Restart** to start over."))
    if not rt["hist"]:
        st.info(t("Clique em **Iniciar** para começar a reprodução. Durante a reprodução, clique no nome de um "
                  "sensor para desligá-lo e veja a rede continuar estimando.",
                  "Click **Start** to begin the replay. During the replay, click a sensor name to switch it off "
                  "and watch the network keep estimating."), icon=":material/play_circle:")
        return
    janela = int(st.session_state.get("rt_janela", 600))
    h = pd.DataFrame(rt["hist"][-janela:])
    rb, rl = f"RB {tq}", "RL + imputação pela média"
    u = cfg.unidade
    ult = h.iloc[-1]
    e_rb, e_rl = (h[rb] - h.Medido).abs().mean(), (h[rl] - h.Medido).abs().mean()
    cob = ((h.Medido >= h.inf) & (h.Medido <= h.sup)).mean()
    k = st.columns(5)
    k[0].metric(t("Medido agora", "Measured now"), f"{C.num(ult.Medido)} {u}")
    k[1].metric(t("Estimado pela rede {q}", "Estimated by {q} network", q=tq), f"{C.num(ult[rb])} {u}",
                t("intervalo {a}–{b}", "interval {a}–{b}", a=C.num(ult.inf, 0), b=C.num(ult.sup, 0)),
                delta_color="off", delta_arrow="off")
    k[2].metric(t("Estimado pela regressão linear", "Estimated by linear regression"), f"{C.num(ult[rl])} {u}")
    k[3].metric(t("Erro médio na janela", "Mean error in window"), f"{C.num(e_rb)} {u}",
                t("RL: {v} {u}", "LR: {v} {u}", v=C.num(e_rl), u=u), delta_color="off", delta_arrow="off")
    k[4].metric(t("Cobertura do intervalo na janela", "Interval coverage in window"), f"{C.num(100 * cob, 0)} %",
                t("sem: {f}", "without: {f}", f=ult.falhas) if ult.falhas else t("todos os sensores ok", "all sensors ok"),
                delta_color="off", delta_arrow="off")
    st.altair_chart(_grafico_tempo_real(h, rb, rl, u), width="stretch")
    st.caption(t("Amostra {p} de {n}. O intervalo sombreado é o intervalo de 90 % da rede; "
                 "as faixas cinza marcam períodos com sensor desligado.",
                 "Sample {p} of {n}. The shaded band is the network's 90 % interval; "
                 "grey bands mark periods with a sensor switched off.", p=rt['pos'], n=len(te)))


def _grafico_tempo_real(h, rb, rl, u):
    series = ["Medido", rb, rl]
    longo = h.melt(id_vars=["t", "falhas"], value_vars=series, var_name="série", value_name="valor")
    longo["série"] = longo["série"].map(tm)
    series_vis = [tm(x) for x in series]
    y_dom = [min(h[series + ["inf"]].min().min(), h.Medido.min()), max(h[series + ["sup"]].max().max(), h.Medido.max())]
    pad = (y_dom[1] - y_dom[0]) * 0.05 or 1
    escala_y = alt.Scale(domain=[y_dom[0] - pad, y_dom[1] + pad])
    titulo_y = t("alvo", "target") + (f" ({u})" if u else "")
    y = alt.Y("valor:Q", title=titulo_y, scale=escala_y, axis=alt.Axis(format="d"))
    # eixo x justo na janela exibida (sem faixas vazias antes da 1.ª e depois da última amostra)
    escala_x = alt.Scale(domain=[int(h.t.min()), int(h.t.max())], nice=False, zero=False)
    camadas = []
    seg = h[h.falhas != ""]
    if not seg.empty:
        grupos = (seg.t.diff() != 1).cumsum()
        faixas = seg.groupby(grupos).agg(t0=("t", "min"), t1=("t", "max"), falhas=("falhas", "first")).reset_index(drop=True)
        camadas.append(alt.Chart(faixas).mark_rect(color="#8a8983", opacity=0.15).encode(
            x=alt.X("t0:Q", scale=escala_x), x2="t1:Q", tooltip=[alt.Tooltip("falhas:N", title=t("sensores desligados", "sensors off"))]))
    camadas.append(alt.Chart(h).mark_area(color=C.COR["RB uint8"], opacity=0.18).encode(
        x=alt.X("t:Q", title=t("amostra", "sample"), scale=escala_x),
        y=alt.Y("inf:Q", scale=escala_y, title=titulo_y), y2="sup:Q"))
    camadas.append(alt.Chart(longo).mark_line(strokeWidth=2).encode(
        x=alt.X("t:Q", scale=escala_x), y=y,
        color=alt.Color("série:N", scale=alt.Scale(domain=series_vis, range=[C.TINTA, C.COR["RB uint8"], "#8a8983"]),
                        legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("série:N", scale=alt.Scale(domain=series_vis, range=[[1, 0], [1, 0], [5, 3]]), legend=None)))
    sel = alt.selection_point(nearest=True, on="pointerover", fields=["t"], empty=False)
    camadas.append(alt.Chart(h).mark_rule(color=C.TINTA2).encode(
        x=alt.X("t:Q", scale=escala_x), opacity=alt.condition(sel, alt.value(0.6), alt.value(0)),
        tooltip=[alt.Tooltip("t:Q", title=t("amostra", "sample")), alt.Tooltip("Medido:Q", title=tm("Medido"), format=",.1f"),
                 alt.Tooltip(f"{rb}:Q", title=tm(rb), format=",.1f"),
                 alt.Tooltip("inf:Q", title=t("limite inferior", "lower bound"), format=",.1f"),
                 alt.Tooltip("sup:Q", title=t("limite superior", "upper bound"), format=",.1f"),
                 alt.Tooltip(f"{rl}:Q", title=tm(rl), format=",.1f"),
                 alt.Tooltip("falhas:N", title=t("sensores desligados", "sensors off"))]
    ).add_params(sel))
    return alt.layer(*camadas).properties(height=360)
