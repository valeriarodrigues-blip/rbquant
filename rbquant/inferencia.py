"""Motor de inferência exata vetorizado, com aritmética nativa por tipo.

O motor calcula P(alvo | evidência) para um lote de amostras
fazendo TODA a conta no tipo escolhido:

    float64 / float32 / float16  produtos no próprio tipo
    int                          ponto fixo: tabelas uint8 (0..255), produtos em
                                 int64 e reescala por deslocamento de bits

Por que a soma = 1 não é um obstáculo: na eliminação de variáveis os fatores
intermediários não precisam estar normalizados. P(alvo | e) = f(alvo, e) /
sum_alvo f(alvo, e), então qualquer fator de escala comum a todos os estados do
alvo (por amostra) se cancela. O motor usa isso para reescalar a cada produto e
evitar overflow (inteiros) e underflow (float16).

Fatores cujo escopo está todo observado não dependem do alvo e são omitidos
(constante por amostra). Variáveis ocultas (não observadas) são somadas no fim.
"""
from __future__ import annotations

import numpy as np

from .quantizacao import ESCALA_UINT8, RedeQuantizada

BITS_ALVO_INT = 16  # mantém o maior valor de cada amostra em [2^16, 2^17) entre produtos
# produto máximo < 2^17 * 255 < 2^25: cabe com folga em int32 (inclusive somas de
# ocultas com cardinalidade até 64). 16 bits de precisão > 11 bits do float16.
TIPO_ACUM_INT = np.int32

_DTYPE = {"float64": np.float64, "float32": np.float32, "float16": np.float16}


class MotorInferencia:
    def __init__(self, rede: RedeQuantizada, aritmetica: str | None = None):
        self.rede = rede
        self.aritmetica = aritmetica or ("int" if rede.tipo == "uint8" else rede.tipo)
        if self.aritmetica == "int" and rede.tipo != "uint8":
            raise ValueError("aritmética inteira exige tabelas uint8")
        # Tabelas no tipo de cálculo (sem passar por float64 no caminho int/float)
        self._tab = {}
        for v, t in rede.tabelas.items():
            if self.aritmetica == "int":
                arr = t.dados                               # uint8 (0..255), sem desquantizar
            elif rede.tipo == "uint8":                      # uint8 desquantizado para ponto flutuante
                arr = t.desquantizar().astype(_DTYPE[self.aritmetica])
            else:
                arr = t.dados.astype(_DTYPE[self.aritmetica], copy=False)
            self._tab[v] = (list(t.escopo), arr)

    # ── utilidades ──────────────────────────────────────────────────────────
    @staticmethod
    def _reduzir(escopo, arr, evid, n):
        """Fixa as variáveis observadas; devolve (vars_restantes, array (n, ...))."""
        obs = [i for i, v in enumerate(escopo) if v in evid]
        livres = [i for i in range(len(escopo)) if i not in obs]
        if not obs:
            return [escopo[i] for i in livres], np.broadcast_to(arr, (n,) + arr.shape)
        a = np.transpose(arr, obs + livres)
        red = a[tuple(evid[escopo[i]] for i in obs)]      # (n, *livres)
        return [escopo[i] for i in livres], red

    @staticmethod
    def _alinhar(arr, vars_arr, vars_uniao):
        """Reorganiza (n, vars_arr...) para broadcast sobre (n, vars_uniao...)."""
        presentes = [v for v in vars_uniao if v in vars_arr]
        a = np.transpose(arr, [0] + [1 + vars_arr.index(v) for v in presentes])
        forma = [a.shape[0]] + [a.shape[1 + presentes.index(v)] if v in vars_arr else 1
                                for v in vars_uniao]
        return a.reshape(forma)

    def _reescalar(self, R):
        eixos = tuple(range(1, R.ndim))
        m = R.max(axis=eixos, keepdims=True)
        if self.aritmetica == "int":
            bits = np.zeros_like(m)
            nz = m > 0
            # posição do bit mais significativo, só com operações inteiras
            mm = m.copy()
            for passo in (16, 8, 4, 2, 1):
                maior = mm >= (1 << passo)
                bits = bits + np.where(maior, passo, 0).astype(bits.dtype)
                mm = np.where(maior, mm >> passo, mm)
            desloc = bits - BITS_ALVO_INT
            direita = np.maximum(desloc, 0)
            esquerda = np.maximum(-desloc, 0)
            esquerda[~nz] = 0
            return np.left_shift(np.right_shift(R, direita), esquerda)
        return R / np.where(m == 0, 1, m).astype(R.dtype)

    # ── consulta ────────────────────────────────────────────────────────────
    def _fatores_relevantes(self, evid, alvo):
        """Fatores na componente do alvo, ligados por variáveis NÃO observadas.

        Após fixar a evidência, cada fator depende só de suas variáveis livres
        (alvo e ocultas). Fatores numa componente sem o alvo multiplicam todas as
        classes pela mesma constante por amostra e podem ser descartados sem
        alterar P(alvo | e). Além de economizar operações, isso evita que uma
        combinação de evidência nunca vista no treino, fora da componente do
        alvo, zere todas as pontuações.
        """
        livres = {v: [x for x in esc if x not in evid] for v, (esc, _) in self._tab.items()}
        comp, mudou = {alvo}, True
        while mudou:
            mudou = False
            for v, lv in livres.items():
                if lv and comp.intersection(lv) and not comp.issuperset(lv):
                    comp.update(lv)
                    mudou = True
        return [self._tab[v] for v, lv in livres.items() if lv and comp.intersection(lv)]

    def pontuacoes(self, evid: dict[str, np.ndarray], alvo: str):
        """Pontuação não normalizada de cada estado do alvo, no tipo de cálculo.

        evid: {variável: array (n,) de estados}. Retorna array (n, card_alvo).
        """
        n = len(next(iter(evid.values())))
        R, vars_R = None, []
        for escopo, arr in self._fatores_relevantes(evid, alvo):
            vars_f, F = self._reduzir(escopo, arr, evid, n)
            if R is None:
                R, vars_R = F.copy(), vars_f
                if self.aritmetica == "int":
                    R = R.astype(TIPO_ACUM_INT)
                continue
            uniao = vars_R + [v for v in vars_f if v not in vars_R]
            R = self._alinhar(R, vars_R, uniao) * self._alinhar(F, vars_f, uniao)
            vars_R = uniao
            R = self._reescalar(R)
        if R is None:                                   # alvo sem ligação com a evidência
            _, arr = self._tab[alvo]
            R, vars_R = self._reduzir(self.rede.tabelas[alvo].escopo, arr, evid, n)
        ocultas = [i + 1 for i, v in enumerate(vars_R) if v != alvo]
        if ocultas:
            if self.aritmetica == "int":
                # após a reescala cada termo é < 2^17; somar H termos cabe em int32 se H < 2^14
                H = int(np.prod([R.shape[i] for i in ocultas]))
                if H < (1 << 14):
                    R = R.sum(axis=tuple(ocultas), dtype=TIPO_ACUM_INT)
                else:
                    R = self._reescalar(R.sum(axis=tuple(ocultas), dtype=np.int64))
                    R = R.astype(TIPO_ACUM_INT)
            else:
                R = R.sum(axis=tuple(ocultas), dtype=R.dtype)
        return R

    def posterior(self, evid, alvo):
        """P(alvo | e) em float64 para relatório (a decisão usa as pontuações).

        Evidência com probabilidade zero no modelo (combinação nunca vista no
        treino, ou probabilidades arredondadas para 0 no formato uint8) recebe
        posterior uniforme. Use ``posterior_e_suporte`` para saber quais amostras.
        """
        return self.posterior_e_suporte(evid, alvo)[0]

    def posterior_e_suporte(self, evid, alvo):
        """Devolve (posterior, sem_suporte), em que sem_suporte marca as amostras
        com pontuação zero em todos os intervalos (posterior uniforme)."""
        s = self.pontuacoes(evid, alvo).astype(np.float64)
        tot = s.sum(axis=1, keepdims=True)
        sem = tot[:, 0] == 0
        s[sem] = 1.0
        tot[sem] = s.shape[1]
        return s / tot, sem

    def prever(self, evid, alvo):
        """Classe de máxima posteriori; devolve (classes, sem_suporte)."""
        s = self.pontuacoes(evid, alvo)
        sem_suporte = s.max(axis=1) == 0
        return np.argmax(s, axis=1), sem_suporte


def evidencias(df_disc, variaveis):
    return {v: df_disc[v].to_numpy(np.int64) for v in variaveis}


def inferir_pgmpy(bn, df_disc, variaveis_ev, alvo, n_max=None):
    """Referência: uma consulta por amostra com VariableElimination do pgmpy."""
    from pgmpy.inference import VariableElimination
    inf = VariableElimination(bn)
    linhas = df_disc if n_max is None else df_disc.iloc[:n_max]
    ev = linhas[variaveis_ev].to_numpy()
    post = np.empty((len(linhas), bn.get_cardinality(alvo)))
    for i, row in enumerate(ev):
        r = inf.query([alvo], evidence=dict(zip(variaveis_ev, map(int, row))),
                      show_progress=False)
        post[i] = r.values
    return post
