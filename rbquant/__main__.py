"""Linha de comando do rbquant.

    python -m rbquant novo dados.csv --alvo vazao      cria configs/<nome>.yaml a partir do CSV
    python -m rbquant verificar configs/x.yaml         confere a configuração e os dados
    python -m rbquant rodar configs/x.yaml             avaliação completa (como no artigo)
    python -m rbquant rodar configs/x.yaml --rapido    versão curta (1 divisão, bins fixos)
    python -m rbquant relatorio configs/x.yaml         relatório HTML dos resultados gravados
    python -m rbquant painel                           abre o painel no navegador

Depois de ``pip install -e .`` também funciona só ``rbquant <comando>``.
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _garantir_semente():
    """O Hill Climbing do pgmpy depende da ordem de hash: fixa PYTHONHASHSEED=0."""
    if os.environ.get("PYTHONHASHSEED") != "0":
        env = {**os.environ, "PYTHONHASHSEED": "0", "PYTHONUTF8": "1"}
        sys.exit(subprocess.call([sys.executable, "-m", "rbquant", *sys.argv[1:]], env=env))


def _detectar_formato(caminho):
    with open(caminho, encoding="utf-8", errors="replace") as f:
        amostra = f.read(20000)
    try:
        sep = csv.Sniffer().sniff(amostra, delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    linhas = amostra.splitlines()[1:50]
    decimal = "," if sep != "," and sum(l.count(",") for l in linhas) > 0 else "."
    return sep, decimal


def cmd_novo(a):
    import pandas as pd
    from .config import modelo_de_config
    sep, dec = _detectar_formato(a.csv)
    sep, dec = a.separador or sep, a.decimal or dec
    df = pd.read_csv(a.csv, sep=sep, decimal=dec, nrows=2000)
    print(f"Colunas encontradas ({len(df.columns)}), separador '{sep}', decimal '{dec}':")
    for c in df.columns:
        print(f"   {c:30s} {str(df[c].dtype):10s} ex.: {df[c].iloc[0]}")
    numericas = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    tempo = None
    from .pipeline import eh_tempo
    for c in df.columns:
        if c not in numericas and eh_tempo(df[c]):
            tempo = c
            break
    if tempo:
        print(f"\nColuna de tempo detectada: '{tempo}' (os dados serão ordenados por ela).")
    ignoradas = [c for c in df.columns if c not in numericas and c != tempo]
    if ignoradas:
        print(f"Colunas de texto que serão ignoradas: {ignoradas}")
    if not a.alvo:
        sugestao = numericas[-1] if numericas else df.columns[-1]
        print("\nAgora rode de novo informando qual coluna é o alvo, por exemplo:\n"
              f"   python -m rbquant novo \"{a.csv}\" --alvo \"{sugestao}\"")
        return
    if a.alvo not in df.columns:
        sys.exit(f"\nERRO: a coluna '{a.alvo}' não existe no CSV.")
    destino = a.saida or os.path.join(RAIZ, "configs", f"{a.nome or os.path.splitext(os.path.basename(a.csv))[0]}.yaml")
    os.makedirs(os.path.dirname(os.path.abspath(destino)), exist_ok=True)
    rel = os.path.relpath(os.path.abspath(a.csv), os.path.dirname(os.path.abspath(destino)))
    cfg = modelo_de_config(rel, a.alvo, a.nome or os.path.splitext(os.path.basename(destino))[0],
                           separador=sep, decimal=dec, coluna_tempo=tempo)
    cfg.salvar(destino)
    print(f"\nConfiguração criada: {destino}\nRevise o arquivo e depois rode:\n"
          f"   python -m rbquant verificar \"{destino}\"\n   python -m rbquant rodar \"{destino}\"")


def cmd_verificar(a):
    from .config import carregar_config
    from .pipeline import carregar_dados
    cfg = carregar_config(a.config)
    df, V, rel = carregar_dados(cfg)
    y = df[cfg.alvo]
    print(f"Configuração '{cfg.nome}' OK.")
    print(f"  dados:    {cfg.caminho_dados}")
    print(f"  linhas:   {rel['linhas_lidas']} lidas, {rel['linhas_removidas']} removidas (vazias), {rel['linhas_usadas']} usadas")
    print(f"  alvo:     {cfg.alvo}  (média {y.mean():.4g}, desvio {y.std():.4g}, mín {y.min():.4g}, máx {y.max():.4g})")
    print(f"  entradas: {len(V)} → {', '.join(V)}")
    print(f"  bins:     entradas {cfg.grade_entrada} × alvo {cfg.grade_alvo};  dobras: {cfg.validacao['dobras']}")
    print(f"  saída:    {cfg.pasta_saida}")


def versao_rapida(cfg):
    from dataclasses import replace
    meio = lambda g: g[len(g) // 2]
    return replace(cfg, validacao={**cfg.validacao, "dobras": 1, "frac_treino_inicial": 0.8},
                   bins_entrada=meio(cfg.grade_entrada), bins_alvo=meio(cfg.grade_alvo),
                   linhas_de_base=["regressao_linear"], falhas_max=min(1, cfg.falhas_max),
                   saida=cfg.pasta_saida + "_rapido")


def cmd_rodar(a):
    from .config import carregar_config
    from .pipeline import executar, tabela_resumo
    cfg = carregar_config(a.config)
    if a.rapido:
        cfg = versao_rapida(cfg)
    ultimo = [""]

    def progresso(frac, msg):
        if msg != ultimo[0]:
            print(f"[{frac * 100:5.1f}%] {msg}", flush=True)
            ultimo[0] = msg
    res = executar(cfg, progresso=progresso)
    t = tabela_resumo(res)
    print("\nResultado (média nas dobras):")
    print(t.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    fora = {k: v for k, v in res["resumo"]["fora_da_faixa"].items() if v > 0.05}
    if fora:
        print("\nATENÇÃO: parte do teste está fora da faixa vista no treino (a rede não extrapola): "
              + ", ".join(f"{k} {v * 100:.0f}%" for k, v in fora.items()))
    print(f"\nArquivos em: {cfg.pasta_saida}")


def cmd_relatorio(a):
    from .config import carregar_config
    from .pipeline import ler_resultados
    from .relatorio import gerar
    cfg = carregar_config(a.config)
    if a.rapido:
        cfg = versao_rapida(cfg)
    if not os.path.exists(os.path.join(cfg.pasta_saida, "resumo.json")):
        extra = " --rapido" if a.rapido else ""
        raise FileNotFoundError(f"Sem resultados em {cfg.pasta_saida}. Rode antes:  python -m rbquant rodar {a.config}{extra}")
    html = gerar(cfg, ler_resultados(cfg), idioma=a.idioma, calibrar=not a.sem_calibracao)
    saida = a.saida or os.path.join(cfg.pasta_saida, "relatorio.html")
    os.makedirs(os.path.dirname(os.path.abspath(saida)), exist_ok=True)
    with open(saida, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Relatório gravado em: {saida}")


def cmd_painel(a):
    app = os.path.join(RAIZ, "app", "painel.py")
    env = {**os.environ, "PYTHONHASHSEED": "0", "PYTHONUTF8": "1"}
    try:
        import streamlit  # noqa: F401
    except ImportError:
        sys.exit("O painel precisa do Streamlit. Instale com:  pip install streamlit")
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", app,
                              "--browser.gatherUsageStats", "false"], cwd=RAIZ, env=env))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rbquant", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("novo", help="cria uma configuração a partir de um CSV")
    p.add_argument("csv")
    p.add_argument("--alvo")
    p.add_argument("--nome")
    p.add_argument("--separador")
    p.add_argument("--decimal")
    p.add_argument("-o", "--saida", help="caminho do .yaml (padrão: configs/<nome>.yaml)")
    p.set_defaults(f=cmd_novo)
    p = sub.add_parser("verificar", help="confere configuração e dados")
    p.add_argument("config")
    p.set_defaults(f=cmd_verificar)
    p = sub.add_parser("rodar", help="executa a avaliação completa")
    p.add_argument("config")
    p.add_argument("--rapido", action="store_true", help="1 divisão 80/20, bins fixos, só RL como base")
    p.set_defaults(f=cmd_rodar)
    p = sub.add_parser("relatorio", help="gera um relatório HTML a partir dos resultados gravados")
    p.add_argument("config")
    p.add_argument("-o", "--saida", help="arquivo .html (padrão: resultados_<nome>/relatorio.html)")
    p.add_argument("--idioma", choices=["pt", "en"], default="pt")
    p.add_argument("--rapido", action="store_true", help="usa os resultados de 'rodar --rapido'")
    p.add_argument("--sem-calibracao", action="store_true", help="não recalcula a calibração (não precisa dos dados)")
    p.set_defaults(f=cmd_relatorio)
    p = sub.add_parser("painel", help="abre o painel no navegador")
    p.set_defaults(f=cmd_painel)
    a = ap.parse_args(argv)
    if a.cmd in ("rodar", "verificar", "relatorio"):
        _garantir_semente()
    try:
        a.f(a)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"ERRO: {e}")


if __name__ == "__main__":
    main()
