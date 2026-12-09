"""Ilustração do sensor virtual (SVG desenhado à mão, sem imagens externas)."""
from i18n import t


def _esc(t):
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def generico(entradas, alvo, mae="", tamanho_int8="", unidade="") -> str:
    """SVG para qualquer base: sensores medidos → rede bayesiana uint8 → alvo estimado."""
    nomes = [_esc(e) for e in entradas]
    if len(nomes) > 7:
        nomes = nomes[:6] + [t("+ {n} sensores", "+ {n} sensors", n=len(entradas) - 6)]
    n = max(len(nomes), 1)
    passo = min(40, 280 / n)
    y0 = 167 - passo * (n - 1) / 2
    caixas, linhas = [], []
    for i, nome in enumerate(nomes):
        y = y0 + i * passo
        caixas.append(f'<rect x="24" y="{y - 14:.1f}" width="190" height="28" rx="5" fill="#183059" stroke="#5d79a8"/>'
                      f'<text x="38" y="{y + 5.5:.1f}" fill="#eef1f6" font-size="15.5">{nome[:22]}</text>')
        linhas.append(f'<path d="M214 {y:.1f} C 260 {y:.1f}, 260 167, 296 167" fill="none" stroke="#3b5788" stroke-width="1.4"/>')
    alvo = _esc(alvo)
    unid = f" {_esc(unidade)}" if unidade else ""
    leitura = t("erro médio {m}{u}", "mean error {m}{u}", m=mae, u=unid) if mae else t("uma estimativa por leitura", "one estimate per reading")
    tabelas = t("{s} de tabelas", "{s} of tables", s=tamanho_int8) if tamanho_int8 else t("tabelas em 8 bits", "8-bit tables")
    T = {k: t(*v) for k, v in {
        "tit": ("Sensor virtual desta base", "Soft sensor for this dataset"),
        "med": ("sensores medidos", "measured sensors"),
        "rb": ("Rede bayesiana uint8", "uint8 Bayesian network"),
        "int": ("só inteiros", "integers only"),
        "est": ("estimado", "estimated")}.items()}
    desc = t("Os sensores medidos ({e}) entram na rede bayesiana de tabelas em 8 bits, que estima {a} na hora.",
             "The measured sensors ({e}) feed the Bayesian network with 8-bit tables, which estimates {a} in real time.",
             e=_esc(", ".join(map(str, entradas))), a=alvo)
    svg = f"""
<svg class="circuito" viewBox="0 0 800 334" role="img" aria-labelledby="t-gen d-gen"
     xmlns="http://www.w3.org/2000/svg" font-family="Archivo, system-ui, sans-serif">
  <title id="t-gen">{T["tit"]}</title>
  <desc id="d-gen">{desc}</desc>
  <defs><marker id="seta-g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
    <path d="M0,0 L10,5 L0,10 z" fill="#e8c983"/></marker></defs>
  <text x="24" y="{y0 - 30:.1f}" fill="#a9b6cc" font-size="15.5">{T["med"]}</text>
  {''.join(linhas)}{''.join(caixas)}
  <rect x="300" y="128" width="250" height="78" rx="8" fill="#1a2f55" stroke="#c98500" stroke-width="2"/>
  <text x="316" y="160" fill="#eef1f6" font-size="18" font-weight="650">{T["rb"]}</text>
  <text x="316" y="186" fill="#a9b6cc" font-size="15.5">{tabelas}, {T["int"]}</text>
  <line x1="552" y1="167" x2="582" y2="167" stroke="#e8c983" stroke-width="1.6" marker-end="url(#seta-g)"/>
  <rect x="586" y="128" width="200" height="78" rx="8" fill="#13274a" stroke="#5d79a8"/>
  <text x="602" y="160" fill="#eef1f6" font-size="18" font-weight="650">{alvo[:16]} {T["est"]}</text>
  <text x="602" y="186" fill="#a9b6cc" font-size="15.5">{leitura}</text>
</svg>"""
    return " ".join(linha.strip() for linha in svg.splitlines() if linha.strip())
