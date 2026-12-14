"""Experiências da Parte 3 para o relatório.

Uso: python experiencias.py [--experiencia e1 e2 e3 e4] [--sementes 10]
"""
import argparse
import csv
import itertools
import random
import statistics
import time
import unicodedata
from pathlib import Path

import sys

# Procura local (procura) e problemas (testes, sudoku)
AL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AL / "procura"))
sys.path.insert(0, str(AL / "testes"))
sys.path.insert(0, str(AL / "sudoku"))

from caixeiro_viajante import ProblemaCaixeiroViajante, cidades_aleatorias
from hill_climbing import HillClimbing
from problema import Problema
from rainhas import ProblemaRainhas
from simulated_annealing import SimulatedAnnealing, escalonamento_exponencial
from sudoku import PUZZLES, ProblemaSudoku

PASTA_RESULTADOS = AL / "resultados"


class ProblemaInstrumentado(Problema):
    def __init__(self, problema: Problema):
        self.problema = problema
        super().__init__(problema.estado_inicial)
        self.avaliacoes = 0
        self.sucessores_gerados = 0
        self.estados = []
        self.valores = []
        self.avaliados = []

    def sucessores(self, estado):
        self.estados.append(estado.valor)
        self.valores.append(self.problema.avaliar(estado))
        sucessores = self.problema.sucessores(estado)
        self.sucessores_gerados += len(sucessores)
        return sucessores

    def avaliar(self, estado):
        valor = self.problema.avaliar(estado)
        self.avaliacoes += 1
        self.avaliados.append((estado.valor, valor))
        return valor

    def estado_inicial_aleatorio(self):
        return self.problema.estado_inicial_aleatorio()

    def solucao(self, estado):
        return self.problema.solucao(estado)


def algoritmos(reinicios: int, t0: float, k: float, t_max: int) -> dict:
    hc, sa = HillClimbing(), SimulatedAnnealing()
    return {
        "original": lambda p: hc.hill_climbing(p),
        "estocástico": lambda p: hc.hill_climbing_stochastic(p),
        "sucessor único": lambda p: hc.hill_climbing_stochastic_single_successor(p),
        f"reinício aleatório ({reinicios})": lambda p: hc.random_restart_hill_climbing(p, reinicios),
        f"simulated annealing (T0={t0:g}, k={k:g}, tmax={t_max})":
            lambda p: sa.simulated_annealing(p, escalonamento_exponencial(t0, k), t_max),
    }


def executar(problema: Problema, algoritmo, semente: int) -> dict:
    random.seed(semente)
    instrumentado = ProblemaInstrumentado(problema)
    inicio = time.perf_counter()
    resultado = algoritmo(instrumentado)
    duracao = time.perf_counter() - inicio
    return {
        "resultado": resultado,
        "valor_final": problema.avaliar(resultado),
        "solucao": problema.solucao(resultado),
        "iteracoes": len(instrumentado.valores),
        "avaliacoes": instrumentado.avaliacoes,
        "sucessores_gerados": instrumentado.sucessores_gerados,
        "tempo_s": duracao,
        "instrumentado": instrumentado,
    }


def pasta(nome: str) -> Path:
    caminho = PASTA_RESULTADOS / nome
    caminho.mkdir(parents=True, exist_ok=True)
    return caminho


def escrever_csv(caminho: Path, linhas: list[dict]) -> None:
    with caminho.open("w", newline="", encoding="utf-8") as ficheiro:
        escritor = csv.DictWriter(ficheiro, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)


def tabela_md(linhas: list[dict]) -> str:
    colunas = list(linhas[0])
    texto = ["| " + " | ".join(colunas) + " |", "|" + "---|" * len(colunas)]
    texto += ["| " + " | ".join(str(linha[c]) for c in colunas) + " |" for linha in linhas]
    return "\n".join(texto)


def media_dp(valores) -> str:
    valores = list(valores)
    casas = 0 if statistics.mean(valores) >= 100 else 2
    if len(valores) < 2:
        return f"{valores[0]:.{casas}f}"
    return f"{statistics.mean(valores):.{casas}f} +/- {statistics.stdev(valores):.{casas}f}"


def carregar_plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
        return plt
    except ImportError:
        print("  matplotlib nao esta instalado (pip install matplotlib): graficos nao gerados.")
        return None


def guardar(plt, fig, caminho: Path, nome: str) -> None:
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(caminho / f"{nome}.{ext}", bbox_inches="tight")
    plt.close(fig)


def e1(sementes: int) -> None:
    print(f"E1: 8 rainhas, 5 variantes, {sementes} tabuleiros iniciais aleatorios")
    saida = pasta("e1_rainhas_variantes")
    algs = algoritmos(reinicios=100, t0=1.0, k=0.999, t_max=5000)
    linhas = []
    for semente in range(sementes):
        gerador = random.Random(semente)
        inicial = tuple(gerador.randrange(8) for _ in range(8))
        for nome, algoritmo in algs.items():
            r = executar(ProblemaRainhas(8, inicial), algoritmo, semente)
            linhas.append({"algoritmo": nome, "semente": semente, "resolvido": int(r["solucao"]),
                           "conflitos_finais": int(-r["valor_final"]), "iteracoes": r["iteracoes"],
                           "avaliacoes": r["avaliacoes"], "sucessores_gerados": r["sucessores_gerados"],
                           "tempo_ms": round(r["tempo_s"] * 1000, 2)})
    escrever_csv(saida / "execucoes.csv", linhas)

    resumo = []
    for nome in algs:
        sel = [l for l in linhas if l["algoritmo"] == nome]
        resumo.append({
            "algoritmo": nome,
            "resolvidos": f"{sum(l['resolvido'] for l in sel)}/{len(sel)}",
            "conflitos finais": media_dp(l["conflitos_finais"] for l in sel),
            "iterações": media_dp(l["iteracoes"] for l in sel),
            "avaliações": media_dp(l["avaliacoes"] for l in sel),
            "sucessores gerados": media_dp(l["sucessores_gerados"] for l in sel),
            "tempo (ms)": media_dp(l["tempo_ms"] for l in sel),
        })
    escrever_resumo(saida, "E1 - 8 rainhas: comparação das variantes", resumo,
                    f"{sementes} tabuleiros iniciais aleatórios (o mesmo para todas as variantes); média +/- desvio-padrão.")

    plt = carregar_plt()
    if plt:
        nomes = list(algs)
        rotulos = ["original", "estocástico", "sucessor\núnico", "reinício\naleatório", "simulated\nannealing"]
        fig, (e1_, e2_) = plt.subplots(1, 2, figsize=(11, 3.8))
        taxas = [statistics.mean(l["resolvido"] for l in linhas if l["algoritmo"] == n) for n in nomes]
        e1_.bar(rotulos, taxas, color="tab:blue")
        e1_.set(ylabel="taxa de sucesso", ylim=(0, 1.05), title="8 rainhas resolvidas")
        for i, t in enumerate(taxas):
            e1_.text(i, t + 0.02, f"{t:.0%}", ha="center", fontsize=9)
        dados = [[l["conflitos_finais"] for l in linhas if l["algoritmo"] == n] for n in nomes]
        e2_.boxplot(dados)
        e2_.set_xticks(range(1, len(rotulos) + 1), rotulos)
        e2_.set(ylabel="conflitos no estado final", title="qualidade do estado final")
        guardar(plt, fig, saida, "variantes")

        fig, eixo = plt.subplots(figsize=(7, 3.8))
        largura = 0.38
        for i, (coluna, rotulo) in enumerate((("avaliacoes", "avaliações"), ("sucessores_gerados", "sucessores gerados"))):
            medias = [statistics.mean(l[coluna] for l in linhas if l["algoritmo"] == n) for n in nomes]
            eixo.bar([x + (i - 0.5) * largura for x in range(len(nomes))], medias, largura, label=rotulo)
        eixo.set_xticks(range(len(nomes)), rotulos)
        eixo.set(ylabel="média por execução", yscale="log", title="custo: avaliações e sucessores gerados")
        eixo.legend(fontsize=8)
        guardar(plt, fig, saida, "custo")


def e2(sementes: int) -> None:
    t0, k, t_max = 100.0, 0.99, 1000
    print(f"E2: simulated annealing no caixeiro viajante (10 cidades, T0={t0:g}, k={k:g}, tmax={t_max}), {sementes} sementes")
    saida = pasta("e2_sa_aceitacao")
    f_t = escalonamento_exponencial(t0, k)
    janela = 50
    linhas, distancias = [], []
    for semente in range(sementes):
        problema = ProblemaCaixeiroViajante(cidades_aleatorias(10, 1))
        r = executar(problema, lambda p: SimulatedAnnealing().simulated_annealing(p, f_t, t_max), semente)
        inst = r["instrumentado"]
        distancias.append(-inst.valores[0])
        # avaliados[0] é o estado inicial
        for t in range(len(inst.estados) - 1):
            atual, valor_atual = inst.estados[t], inst.valores[t]
            candidato, valor_candidato = inst.avaliados[t + 1]
            aceite = inst.estados[t + 1] == candidato and candidato != atual
            linhas.append({"semente": semente, "t": t, "temperatura": round(f_t(t), 6),
                           "distancia_atual": round(-valor_atual, 3), "distancia_candidato": round(-valor_candidato, 3),
                           "pior": int(valor_candidato < valor_atual - 1e-9), "aceite": int(aceite)})
    escrever_csv(saida / "iteracoes.csv", linhas)

    resumo = []
    for inicio in range(0, t_max, 200):
        sel = [l for l in linhas if inicio <= l["t"] < inicio + 200 and l["pior"]]
        resumo.append({"iterações": f"{inicio}-{inicio + 199}",
                       "temperatura": f"{f_t(inicio):.2f} -> {f_t(inicio + 199):.3f}",
                       "pioras propostas": len(sel),
                       "pioras aceites": f"{(sum(l['aceite'] for l in sel) / len(sel)) if sel else 0:.0%}"})
    finais = [statistics.mean(l["distancia_atual"] for l in linhas if l["semente"] == s and l["t"] == max(
        m["t"] for m in linhas if m["semente"] == s)) for s in range(sementes)]
    escrever_resumo(saida, "E2 - Simulated annealing: aceitação de pioras", resumo,
                    f"Caixeiro viajante com 10 cidades, T(t) = {t0:g}*{k:g}^t, {sementes} sementes. "
                    f"Distância inicial {statistics.mean(distancias):.1f}, final {media_dp(finais)}.")

    plt = carregar_plt()
    if plt:
        fig, (e1_, e2_) = plt.subplots(1, 2, figsize=(11, 3.8))
        ts, taxas = [], []
        for inicio in range(0, t_max, janela):
            sel = [l for l in linhas if inicio <= l["t"] < inicio + janela and l["pior"]]
            if sel:
                ts.append(inicio + janela / 2)
                taxas.append(sum(l["aceite"] for l in sel) / len(sel))
        e1_.plot(ts, taxas, marker="o", color="tab:red", label="pioras aceites")
        e1_.set(xlabel="iteração t", ylabel=f"fração de pioras aceites (janelas de {janela})", ylim=(-0.02, 1.02),
                title="aceitação de estados de menor valor")
        eixo_t = e1_.twinx()
        eixo_t.plot(range(t_max), [f_t(t) for t in range(t_max)], color="tab:gray", ls="--", label="temperatura")
        eixo_t.set_ylabel("temperatura T(t)")
        eixo_t.grid(False)
        e1_.legend(loc="upper right", fontsize=8)
        eixo_t.legend(loc="center right", fontsize=8)
        for semente in range(min(sementes, 5)):
            sel = [l for l in linhas if l["semente"] == semente]
            e2_.plot([l["t"] for l in sel], [l["distancia_atual"] for l in sel], alpha=0.8, label=f"semente {semente}")
        e2_.set(xlabel="iteração t", ylabel="distância do percurso atual", title="evolução do estado atual")
        e2_.legend(fontsize=8)
        guardar(plt, fig, saida, "aceitacao")


def e3(sementes: int) -> None:
    print(f"E3: caixeiro viajante com 10, 20 e 30 cidades, {sementes} percursos iniciais aleatorios")
    saida = pasta("e3_caixeiro_parametros")
    hc, sa = HillClimbing(), SimulatedAnnealing()
    algs = {
        "hill-climbing original": lambda p: hc.hill_climbing(p),
        "reinício aleatório (20)": lambda p: hc.random_restart_hill_climbing(p, 20),
        "SA slide (k=0.99, tmax=1000)": lambda p: sa.simulated_annealing(p, escalonamento_exponencial(100, 0.99), 1000),
        "SA lento (k=0.999, tmax=10000)": lambda p: sa.simulated_annealing(p, escalonamento_exponencial(100, 0.999), 10000),
    }
    linhas = []
    for n in (10, 20, 30):
        cidades = cidades_aleatorias(n, 1)
        for semente in range(sementes):
            gerador = random.Random(semente)
            inicial = (0, *gerador.sample(range(1, n), n - 1))
            for nome, algoritmo in algs.items():
                problema = ProblemaCaixeiroViajante(cidades, inicial)
                r = executar(problema, algoritmo, semente)
                linhas.append({"cidades": n, "algoritmo": nome, "semente": semente,
                               "distancia": round(-r["valor_final"], 3), "avaliacoes": r["avaliacoes"],
                               "sucessores_gerados": r["sucessores_gerados"],
                               "tempo_s": round(r["tempo_s"], 3)})
        print(f"  {n} cidades concluido")
    escrever_csv(saida / "execucoes.csv", linhas)

    melhor = {n: min(l["distancia"] for l in linhas if l["cidades"] == n) for n in (10, 20, 30)}
    resumo = []
    for n, nome in itertools.product((10, 20, 30), algs):
        sel = [l for l in linhas if l["cidades"] == n and l["algoritmo"] == nome]
        resumo.append({"cidades": n, "algoritmo": nome,
                       "distância": media_dp(l["distancia"] for l in sel),
                       "acima do melhor encontrado": f"{(statistics.mean(l['distancia'] for l in sel) / melhor[n] - 1):.1%}",
                       "avaliações": media_dp(l["avaliacoes"] for l in sel),
                       "sucessores gerados": media_dp(l["sucessores_gerados"] for l in sel),
                       "tempo (s)": media_dp(l["tempo_s"] for l in sel)})
    escrever_resumo(saida, "E3 - Caixeiro viajante: parâmetros do SA e tamanho do problema", resumo,
                    f"{sementes} percursos iniciais aleatórios por tamanho (cidades geradas com a semente 1); "
                    "'melhor encontrado' = menor distância obtida por qualquer algoritmo nesse tamanho.")

    plt = carregar_plt()
    if plt:
        fig, eixo = plt.subplots(figsize=(8, 4))
        largura = 0.2
        for i, nome in enumerate(algs):
            excesso = [statistics.mean(l["distancia"] for l in linhas if l["cidades"] == n and l["algoritmo"] == nome)
                       / melhor[n] - 1 for n in (10, 20, 30)]
            eixo.bar([x + (i - 1.5) * largura for x in range(3)], excesso, largura, label=nome)
        eixo.set_xticks(range(3), ["10 cidades", "20 cidades", "30 cidades"])
        eixo.set(ylabel="distância média acima da melhor encontrada", title="caixeiro viajante: qualidade por tamanho")
        eixo.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        eixo.legend(fontsize=8)
        guardar(plt, fig, saida, "qualidade")


def e4(sementes: int) -> None:
    print(f"E4: Sudoku, 3 puzzles x 5 variantes, {sementes} sementes")
    saida = pasta("e4_sudoku")
    algs = algoritmos(reinicios=50, t0=1.0, k=0.9995, t_max=15000)
    linhas, trajetorias = [], {}
    for puzzle in ("facil", "medio", "dificil"):
        for semente in range(sementes):
            random.seed(semente)
            inicial = ProblemaSudoku(PUZZLES[puzzle]).estado_inicial_aleatorio().grelha
            for nome, algoritmo in algs.items():
                r = executar(ProblemaSudoku(PUZZLES[puzzle], inicial), algoritmo, semente)
                linhas.append({"puzzle": puzzle, "algoritmo": nome, "semente": semente,
                               "resolvido": int(r["solucao"]), "conflitos_finais": int(-r["valor_final"]),
                               "iteracoes": r["iteracoes"], "avaliacoes": r["avaliacoes"],
                               "sucessores_gerados": r["sucessores_gerados"], "tempo_s": round(r["tempo_s"], 3)})
                if puzzle == "medio" and semente == 0 and not nome.startswith("reinício"):
                    trajetorias[nome] = [-v for v in r["instrumentado"].valores]
        print(f"  puzzle {puzzle} concluido")
    escrever_csv(saida / "execucoes.csv", linhas)

    resumo = []
    for puzzle, nome in itertools.product(("facil", "medio", "dificil"), algs):
        sel = [l for l in linhas if l["puzzle"] == puzzle and l["algoritmo"] == nome]
        resumo.append({"puzzle": puzzle, "algoritmo": nome,
                       "resolvidos": f"{sum(l['resolvido'] for l in sel)}/{len(sel)}",
                       "conflitos finais": media_dp(l["conflitos_finais"] for l in sel),
                       "avaliações": media_dp(l["avaliacoes"] for l in sel),
                       "sucessores gerados": media_dp(l["sucessores_gerados"] for l in sel),
                       "tempo (s)": media_dp(l["tempo_s"] for l in sel)})
    escrever_resumo(saida, "E4 - Sudoku: variantes por puzzle", resumo,
                    f"{sementes} estados iniciais aleatórios por puzzle (o mesmo para todas as variantes); "
                    "pistas: fácil 30, médio 32, difícil 28.")

    plt = carregar_plt()
    if plt:
        nomes = list(algs)
        rotulos = ["original", "estocástico", "sucessor único", "reinício aleatório", "simulated annealing"]
        fig, (e1_, e2_) = plt.subplots(1, 2, figsize=(12, 4))
        largura = 0.16
        for i, nome in enumerate(nomes):
            medias = [statistics.mean(l["conflitos_finais"] for l in linhas if l["puzzle"] == p and l["algoritmo"] == nome)
                      for p in ("facil", "medio", "dificil")]
            e1_.bar([x + (i - 2) * largura for x in range(3)], medias, largura, label=rotulos[i])
        e1_.set_xticks(range(3), ["fácil (30 pistas)", "médio (32)", "difícil (28)"])
        e1_.set(ylabel="conflitos no estado final (média)", title="Sudoku: qualidade do estado final")
        e1_.legend(fontsize=8)
        for i, (nome, rotulo) in enumerate(zip(nomes, rotulos)):
            if nome in trajetorias:
                e2_.plot(trajetorias[nome], label=rotulo, alpha=0.85, color=f"C{i}")
        e2_.set(xlabel="iteração", ylabel="conflitos do estado atual", xscale="symlog",
                title="evolução da procura (puzzle médio, semente 0)")
        e2_.legend(fontsize=8)
        guardar(plt, fig, saida, "sudoku")


def escrever_resumo(saida: Path, titulo: str, linhas: list[dict], nota: str) -> None:
    texto = f"# {titulo}\n\n{nota}\n\n{tabela_md(linhas)}\n"
    (saida / "resumo.md").write_text(texto, encoding="utf-8")
    print(unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode())


EXPERIENCIAS = {"e1": e1, "e2": e2, "e3": e3, "e4": e4}


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiencias da Parte 3 para o relatorio")
    parser.add_argument("--experiencia", nargs="+", choices=tuple(EXPERIENCIAS), default=list(EXPERIENCIAS))
    parser.add_argument("--sementes", type=int, default=10)
    parser.add_argument("--sementes-rainhas", type=int, default=30)
    args = parser.parse_args()
    for nome in args.experiencia:
        inicio = time.perf_counter()
        EXPERIENCIAS[nome](args.sementes_rainhas if nome == "e1" else args.sementes)
        print(f"({nome} em {time.perf_counter() - inicio:.0f} s; resultados em {PASTA_RESULTADOS})\n")


if __name__ == "__main__":
    main()
