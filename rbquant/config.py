"""Configuração de um problema de sensor virtual a partir de um arquivo YAML.

Um arquivo de configuração descreve QUALQUER base em CSV: onde está, qual coluna
é o alvo, quais são as entradas e como preparar os dados. O mesmo código roda
qualquer planta, sem editar Python.

Exemplo mínimo:

    nome: minha_planta
    dados: dados/minha_planta.csv
    alvo: vazao

Todos os outros campos têm valor padrão (ver ``PADROES``).
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

import yaml

PADROES = {
    "entradas": "todas",            # lista de colunas, ou "todas" (todas as numéricas exceto o alvo)
    "excluir": [],                  # colunas a ignorar quando entradas = "todas"
    "separador": ",",               # ";" em CSV exportado pelo Excel em português
    "decimal": ".",                 # "," em CSV exportado pelo Excel em português
    "coluna_tempo": None,           # se houver, ordena por ela e não a usa como entrada
    "gerar": {},                    # atributos derivados (ver Config.gerar)
    "deslocamento_alvo": 0,         # k > 0: estima o alvo k amostras à frente (tempo morto)
    "validacao": {"dobras": 5, "frac_treino_inicial": 0.5, "intervalo": 10},
    "bins_entrada": [3, 5, 8, 10, 12],   # um número fixo ou uma lista (escolha por validação interna)
    "bins_alvo": [3, 5, 8, 12, 16],
    "max_pais": 3,
    "pontuacao": "bic",             # bic, k2 ou bdeu
    "tipos": ["float64", "float32", "float16", "uint8"],
    "falhas_max": 2,                # testa a queda de até N entradas ao mesmo tempo
    "linhas_de_base": ["regressao_linear", "floresta", "mlp"],
    "unidade": "",                  # só para rótulos (ex.: "t/h")
    "saida": None,                  # pasta de resultados; padrão: resultados_<nome> na raiz do projeto
}


@dataclass
class Config:
    nome: str
    dados: str
    alvo: str
    entradas: list[str] | str = "todas"
    excluir: list[str] = field(default_factory=list)
    separador: str = ","
    decimal: str = "."
    coluna_tempo: str | None = None
    gerar: dict = field(default_factory=dict)
    """Atributos derivados, criados ANTES da validação:

        gerar:
          atrasos: {corrente: [1, 2]}  # cria corrente-1, corrente-2 (valor de 1 e 2 amostras antes)
          janelas: {corrente: [10]}  # cria corrente_med10 e corrente_dp10 (média e desvio móveis, só passado)
    """
    deslocamento_alvo: int = 0
    validacao: dict = field(default_factory=lambda: dict(PADROES["validacao"]))
    bins_entrada: list[int] | int = field(default_factory=lambda: list(PADROES["bins_entrada"]))
    bins_alvo: list[int] | int = field(default_factory=lambda: list(PADROES["bins_alvo"]))
    max_pais: int = 3
    pontuacao: str = "bic"
    tipos: list[str] = field(default_factory=lambda: list(PADROES["tipos"]))
    falhas_max: int = 2
    linhas_de_base: list[str] = field(default_factory=lambda: list(PADROES["linhas_de_base"]))
    unidade: str = ""
    saida: str | None = None
    origem: str | None = None       # caminho do YAML (preenchido ao carregar)

    # ── caminhos ────────────────────────────────────────────────────────────
    def _base(self) -> str:
        return os.path.dirname(os.path.abspath(self.origem)) if self.origem else os.getcwd()

    @property
    def caminho_dados(self) -> str:
        return self.dados if os.path.isabs(self.dados) else os.path.normpath(os.path.join(self._base(), self.dados))

    @property
    def pasta_saida(self) -> str:
        if self.saida:
            return self.saida if os.path.isabs(self.saida) else os.path.normpath(os.path.join(self._base(), self.saida))
        base = self._base()
        if os.path.basename(base) == "configs":          # configs/x.yaml → resultados_x na raiz do projeto
            base = os.path.dirname(base)
        return os.path.join(base, f"resultados_{self.nome}")

    # ── grades de bins ─────────────────────────────────────────────────────
    @staticmethod
    def _lista(v) -> list[int]:
        return [int(x) for x in (v if isinstance(v, (list, tuple)) else [v])]

    @property
    def grade_entrada(self) -> list[int]:
        return self._lista(self.bins_entrada)

    @property
    def grade_alvo(self) -> list[int]:
        return self._lista(self.bins_alvo)

    def validar(self):
        erros = []
        if not self.nome or not str(self.nome).replace("_", "").replace("-", "").isalnum():
            erros.append("'nome' deve ter só letras, números, _ ou - (vira nome de pasta).")
        if self.pontuacao not in ("bic", "k2", "bdeu"):
            erros.append("'pontuacao' deve ser bic, k2 ou bdeu.")
        tipos_ok = {"float64", "float32", "float16", "uint8"}
        if not set(self.tipos) <= tipos_ok or "float64" not in self.tipos:
            erros.append(f"'tipos' deve conter float64 e só valores de {sorted(tipos_ok)}.")
        if any(b < 2 for b in self.grade_entrada + self.grade_alvo):
            erros.append("Número de bins deve ser >= 2.")
        if int(self.max_pais) < 1:
            erros.append("'max_pais' deve ser >= 1.")
        v = self.validacao
        if int(v.get("dobras", 5)) < 1 or not 0.1 <= float(v.get("frac_treino_inicial", .5)) <= 0.9:
            erros.append("'validacao': dobras >= 1 e frac_treino_inicial entre 0,1 e 0,9.")
        bases_ok = {"regressao_linear", "floresta", "mlp"}
        if not set(self.linhas_de_base) <= bases_ok:
            erros.append(f"'linhas_de_base' aceita apenas {sorted(bases_ok)}.")
        if erros:
            raise ValueError("Configuração inválida:\n  - " + "\n  - ".join(erros))
        return self

    def para_dict(self) -> dict:
        d = asdict(self)
        d.pop("origem", None)
        return d

    def salvar(self, caminho: str):
        with open(caminho, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.para_dict(), f, allow_unicode=True, sort_keys=False)


def carregar_config(caminho: str) -> Config:
    with open(caminho, encoding="utf-8") as f:
        bruto = yaml.safe_load(f) or {}
    faltando = [c for c in ("nome", "dados", "alvo") if c not in bruto]
    if faltando:
        raise ValueError(f"{caminho}: faltam os campos obrigatórios {faltando}.")
    desconhecidos = set(bruto) - set(PADROES) - {"nome", "dados", "alvo"}
    if desconhecidos:
        raise ValueError(f"{caminho}: campos desconhecidos {sorted(desconhecidos)}. "
                         f"Campos aceitos: nome, dados, alvo, {', '.join(PADROES)}.")
    validacao = {**PADROES["validacao"], **(bruto.pop("validacao", None) or {})}
    if "tipos" in bruto:   # "int8" era o nome antigo do formato uint8; aceito por compatibilidade
        bruto["tipos"] = ["uint8" if t == "int8" else t for t in bruto["tipos"]]
    cfg = Config(**bruto, validacao=validacao, origem=os.path.abspath(caminho))
    return cfg.validar()


def modelo_de_config(caminho_csv: str, alvo: str, nome: str | None = None, **extras) -> Config:
    """Cria uma configuração inicial para um CSV (usada por ``rbquant novo`` e pelo painel)."""
    nome = nome or os.path.splitext(os.path.basename(caminho_csv))[0].replace(" ", "_")
    nome = "".join(ch for ch in nome if ch.isalnum() or ch in "_-") or "base"
    return Config(nome=nome, dados=caminho_csv, alvo=alvo, **extras).validar()
