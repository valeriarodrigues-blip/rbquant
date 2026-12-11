"""Abre cada página do painel em modo de teste (sem navegador) e confere que não há erro.

    python testes/test_painel.py
Usa a base sintética de exemplos/ (configs/exemplo_sintetico.yaml). Se ainda não houver
resultados dessa base, o teste roda o protocolo completo antes (cerca de 1 a 2 minutos).
"""
import os
import sys

from streamlit.testing.v1 import AppTest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGINAS = ["inicio", "dados", "treinar", "falhas", "tempo_real"]

MOLDE = '''
import os, sys
sys.path.insert(0, os.path.join({raiz!r}, "app"))
import streamlit as st
st.session_state.setdefault("lang", {lang!r})
import comum as C, paginas as P
if "cfg" not in st.session_state:
    C.selecionar_config(os.path.join({raiz!r}, "configs", {cfg!r}))
P.{pagina}()
'''


def abrir(pagina, cfg="exemplo_sintetico.yaml", timeout=120, lang="pt"):
    caminho = os.path.join(RAIZ, "testes", f"_pagina_{pagina}_{lang}.py")
    with open(caminho, "w", encoding="utf-8") as f:
        f.write(MOLDE.format(raiz=RAIZ, cfg=cfg, pagina=pagina, lang=lang))
    at = AppTest.from_file(caminho, default_timeout=timeout)
    at.run()
    return at, caminho


def testar_execucao_rapida():
    """Base sintética: clica em Executar (modo rápido) e abre o tempo real com o resultado."""
    at, caminho = abrir("treinar", cfg="exemplo_sintetico.yaml", timeout=300)
    next(b for b in at.button if b.label == "Executar").click().run()
    erros = [e.value for e in at.exception] + [e.value for e in at.error]
    ok = not erros and any("Concluído" in s.value for s in at.success)
    print(f"{'ok  ' if ok else 'ERRO'} treinar (exemplo sintético, modo rápido)" + (f": {erros}" if erros else ""))
    os.remove(caminho)
    return not ok


def testar_app_completo():
    """Abre o painel inteiro (navegação no topo, escolha da base, página inicial)."""
    at = AppTest.from_file(os.path.join(RAIZ, "app", "painel.py"), default_timeout=300)
    at.run()
    erros = [e.value for e in at.exception] + [e.value for e in at.error]
    print(f"{'ERRO' if erros else 'ok  '} painel completo" + (f": {erros}" if erros else ""))
    return bool(erros)


# Palavras que só aparecem em português: se surgirem com o painel em inglês, faltou traduzir algo.
PT = ("ção", "ções", "ão ", " não ", " da ", " das ", " dos ", " com ", " para ", "Clique", "Execute", "amostras",
      "sensores", "Rede ", "rede ", "Erro ", "Base ")


def textos(at):
    partes = []
    for tipo in ("title", "subheader", "markdown", "caption", "info", "warning", "success", "error"):
        partes += [str(getattr(e, "value", "")) for e in getattr(at, tipo)]
    for tipo in ("button", "checkbox", "selectbox", "multiselect", "radio", "metric", "expander", "tabs"):
        for e in getattr(at, tipo, []):
            partes.append(str(getattr(e, "label", "")))
    return partes


def testar_ingles():
    """Abre cada página em inglês e procura restos de português na tela."""
    falhou = False
    for pg in PAGINAS:
        at, caminho = abrir(pg, lang="en")
        erros = [e.value for e in at.exception] + [e.value for e in at.error]
        sobras = sorted({x[:70] for x in textos(at) for w in PT if w in x})
        sobras = [x for x in sobras if not x.startswith("`")]
        ok = not erros and not sobras
        print(f"{'ok  ' if ok else 'ERRO'} {pg} (inglês)" + (f": {erros}" if erros else "")
              + (f"\n       ainda em português: {sobras}" if sobras else ""))
        falhou |= not ok
        os.remove(caminho)
    return falhou


def garantir_resultados(cfg="exemplo_sintetico.yaml"):
    """As páginas de queda de sensores e tempo real precisam de resultados gravados."""
    sys.path.insert(0, RAIZ)
    from rbquant.config import carregar_config
    from rbquant.pipeline import executar
    c = carregar_config(os.path.join(RAIZ, "configs", cfg))
    if not os.path.exists(os.path.join(c.pasta_saida, "resumo.json")):
        print(f"rodando o protocolo em {cfg} para gerar resultados…")
        executar(c)


def testar_relatorio(cfg="exemplo_sintetico.yaml"):
    """Gera o relatório HTML em português e em inglês a partir dos resultados gravados."""
    sys.path.insert(0, RAIZ)
    from rbquant.config import carregar_config
    from rbquant.pipeline import ler_resultados
    from rbquant.relatorio import gerar
    c = carregar_config(os.path.join(RAIZ, "configs", cfg))
    falhou = False
    for lg in ("pt", "en"):
        html = gerar(c, ler_resultados(c), idioma=lg)
        ok = html.startswith("<!DOCTYPE html>") and "vegaEmbed" in html and html.count('"$schema"') >= 5
        print(f"{'ok  ' if ok else 'ERRO'} relatório HTML ({lg})")
        falhou |= not ok
    return falhou


def main():
    garantir_resultados()
    falhou_rel = testar_relatorio()
    falhou = falhou_rel | testar_app_completo()
    falhou |= testar_execucao_rapida()
    falhou |= testar_ingles()
    for pg in PAGINAS:
        at, caminho = abrir(pg)
        erros = [e.value for e in at.exception] + [e.value for e in at.error]
        print(f"{'ERRO' if erros else 'ok  '} {pg}" + (f": {erros}" if erros else ""))
        falhou |= bool(erros)
        if pg == "tempo_real" and not erros:     # aperta ▶ e deixa o fragmento avançar
            next(b for b in at.button if b.label == "Iniciar").click().run()
            at.run()
            pos = at.session_state["rt"]["pos"]
            print(f"     tempo real avançou {pos} amostras")
            falhou |= pos == 0
        os.remove(caminho)
    sys.exit(1 if falhou else 0)


if __name__ == "__main__":
    main()
