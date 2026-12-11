"""Gera os relatórios de exemplo do site (GitHub Pages) a partir das bases PÚBLICAS.

    python scripts/gerar_demo.py            usa resultados já gravados (rode antes 'rodar')
    python scripts/gerar_demo.py --rodar    roda o protocolo completo antes (demora)

Grava docs/demo/<base>_pt.html e docs/demo/<base>_en.html. Só as bases desta lista
entram no site; nunca acrescente uma base com dados confidenciais.
"""
import os
import subprocess
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUBLICAS = ["turbina_gas_uci", "qualidade_ar_uci"]


def main():
    env = {**os.environ, "PYTHONHASHSEED": "0", "PYTHONUTF8": "1"}
    os.makedirs(os.path.join(RAIZ, "docs", "demo"), exist_ok=True)
    for base in PUBLICAS:
        cfg = os.path.join("configs", f"{base}.yaml")
        if "--rodar" in sys.argv:
            subprocess.check_call([sys.executable, "-m", "rbquant", "rodar", cfg], cwd=RAIZ, env=env)
        for lg in ("pt", "en"):
            saida = os.path.join("docs", "demo", f"{base}_{lg}.html")
            subprocess.check_call([sys.executable, "-m", "rbquant", "relatorio", cfg, "--idioma", lg, "-o", saida],
                                  cwd=RAIZ, env=env)


if __name__ == "__main__":
    main()
