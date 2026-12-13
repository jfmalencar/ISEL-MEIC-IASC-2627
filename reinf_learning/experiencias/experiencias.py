"""Experiências da Parte 2 para o relatório.

Uso: python experiencias.py [--experiencia e1 e2 e3 e6 e7] [--sementes 10] [--episodios 100000]
"""
import argparse
import csv
import random
import statistics
import time
from pathlib import Path

import sys

# Aprendizagem por reforço (aprendizagem) e problemas (testes, blackjack)
RL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL / "aprendizagem"))
sys.path.insert(0, str(RL / "blackjack"))
sys.path.insert(0, str(RL / "testes"))

from agente import Agente
from algoritmos._comum import ConfiguracaoTreino
from algoritmos.dyna_q.treino import TreinoDynaQ
from algoritmos.q_learning.treino import TreinoQLearning
from algoritmos.qme.treino import TreinoQME
from algoritmos.sarsa.treino import TreinoSARSA
from ambiente.blackjack_ambiente_52 import EstadoBlackjack
from cliff_walking_ambiente import AmbienteCliffWalking
from q_learning import QLearning
from sarsa import SARSA

PASTA_RESULTADOS = RL / "resultados"
TREINOS = {"Q-Learning": TreinoQLearning, "SARSA": TreinoSARSA, "Dyna-Q": TreinoDynaQ, "QME": TreinoQME}
BLOCO = 1000
NUM_AVALIACAO = 10_000


def treinar_blackjack(classe, semente: int, episodios: int) -> dict:
    random.seed(semente)
    treino = classe(ConfiguracaoTreino(algoritmo="", num_episodios=episodios,
                                       num_avaliacao=NUM_AVALIACAO, semente=semente))
    blocos, max_q, soma = [], [], [0.0]

    def ao_fim_episodio(episodio, recompensa, algoritmo):
        soma[0] += recompensa
        if episodio % BLOCO == 0:
            blocos.append(soma[0] / BLOCO)
            max_q.append(max(algoritmo.mem_aprend.Q.values()))
            soma[0] = 0.0

    inicio = time.perf_counter()
    resultado = treino.treinar(ao_fim_episodio)
    return {"semente": semente, "blocos": blocos, "max_q": max_q, "resultado": resultado,
            "tempo_s": time.perf_counter() - inicio}


_cache = {}


def treinos_blackjack(sementes: int, episodios: int) -> dict:
    chave = (sementes, episodios)
    if chave not in _cache:
        _cache[chave] = {nome: [treinar_blackjack(classe, 42 + i, episodios) for i in range(sementes)]
                         for nome, classe in TREINOS.items()}
    return _cache[chave]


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


def media_dp(valores, casas: int = 3) -> str:
    valores = list(valores)
    if len(valores) < 2:
        return f"{valores[0]:.{casas}f}"
    return f"{statistics.mean(valores):.{casas}f} +/- {statistics.stdev(valores):.{casas}f}"


def escrever_resumo(saida: Path, titulo: str, linhas: list[dict], nota: str) -> None:
    texto = f"# {titulo}\n\n{nota}\n\n{tabela_md(linhas)}\n"
    (saida / "resumo.md").write_text(texto, encoding="utf-8")
    print(texto)


def carregar_plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
        return plt
    except ImportError:
        print("  matplotlib não está instalado (pip install matplotlib): gráficos não gerados.")
        return None


def guardar(plt, fig, caminho: Path, nome: str) -> None:
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(caminho / f"{nome}.{ext}", bbox_inches="tight")
    plt.close(fig)


def curva_media(execucoes: list[dict], campo: str):
    colunas = list(zip(*(e[campo] for e in execucoes)))
    medias = [statistics.mean(c) for c in colunas]
    dps = [statistics.stdev(c) if len(c) > 1 else 0.0 for c in colunas]
    return medias, dps


def e1(sementes: int, episodios: int) -> None:
    print(f"E1: curva de aprendizagem no blackjack, {episodios} episódios, {sementes} sementes")
    saida = pasta("e1_curva_aprendizagem")
    treinos = treinos_blackjack(sementes, episodios)
    linhas = []
    for nome, execucoes in treinos.items():
        medias, dps = curva_media(execucoes, "blocos")
        for i, (m, d) in enumerate(zip(medias, dps)):
            linhas.append({"algoritmo": nome, "episodio": (i + 1) * BLOCO,
                           "recompensa_media": round(m, 4), "desvio_padrao": round(d, 4)})
    escrever_csv(saida / "curva.csv", linhas)

    plt = carregar_plt()
    if plt:
        fig, eixo = plt.subplots(figsize=(8, 4))
        for i, nome in enumerate(treinos):
            sel = [l for l in linhas if l["algoritmo"] == nome]
            x = [l["episodio"] for l in sel]
            m = [l["recompensa_media"] for l in sel]
            d = [l["desvio_padrao"] for l in sel]
            eixo.plot(x, m, label=nome, color=f"C{i}")
            eixo.fill_between(x, [a - b for a, b in zip(m, d)], [a + b for a, b in zip(m, d)],
                              color=f"C{i}", alpha=0.15)
        eixo.set(xlabel="episódio de treino", ylabel=f"recompensa média (blocos de {BLOCO})",
                 title=f"Blackjack: aprendizagem com epsilon = 0.1 ({sementes} sementes)")
        eixo.legend(fontsize=8)
        guardar(plt, fig, saida, "curva")


def e2(sementes: int, episodios: int) -> None:
    print(f"E2: avaliação sôfrega no blackjack ({NUM_AVALIACAO} jogos por semente)")
    saida = pasta("e2_avaliacao")
    treinos = treinos_blackjack(sementes, episodios)
    linhas, resumo = [], []
    for nome, execucoes in treinos.items():
        for e in execucoes:
            r = e["resultado"]
            linhas.append({"algoritmo": nome, "semente": e["semente"],
                           "recompensa_media": round(r.recompensa_avaliacao / NUM_AVALIACAO, 4),
                           "vitorias": r.vitorias_avaliacao / NUM_AVALIACAO,
                           "derrotas": r.derrotas_avaliacao / NUM_AVALIACAO,
                           "empates": r.empates_avaliacao / NUM_AVALIACAO,
                           "estados_q": len(r.agente.memoria.Q) // 2,
                           "tempo_treino_s": round(e["tempo_s"], 2)})
        sel = [l for l in linhas if l["algoritmo"] == nome]
        resumo.append({"algoritmo": nome,
                       "recompensa média": media_dp(l["recompensa_media"] for l in sel),
                       "vitórias": media_dp(l["vitorias"] for l in sel),
                       "derrotas": media_dp(l["derrotas"] for l in sel),
                       "empates": media_dp(l["empates"] for l in sel),
                       "tempo de treino (s)": media_dp((l["tempo_treino_s"] for l in sel), 1)})
    escrever_csv(saida / "execucoes.csv", linhas)
    escrever_resumo(saida, "E2 - Blackjack: avaliação com epsilon = 0", resumo,
                    f"{episodios} episódios de treino e {NUM_AVALIACAO} de avaliação por semente; "
                    f"média +/- desvio-padrão entre {sementes} sementes.")

    plt = carregar_plt()
    if plt:
        fig, eixo = plt.subplots(figsize=(6, 3.8))
        nomes = list(treinos)
        eixo.boxplot([[l["recompensa_media"] for l in linhas if l["algoritmo"] == n] for n in nomes])
        eixo.set_xticks(range(1, len(nomes) + 1), nomes)
        eixo.set(ylabel="recompensa média por jogo", title="Avaliação da política sôfrega")
        guardar(plt, fig, saida, "avaliacao")


def e3(sementes: int, episodios: int) -> None:
    print("E3: política e valor aprendidos no blackjack")
    saida = pasta("e3_politica")
    treinos = treinos_blackjack(sementes, episodios)
    linhas = []
    for nome, execucoes in treinos.items():
        for as_utilizavel in (0, 1):
            for soma in range(12, 22):
                for dealer in range(1, 11):
                    s = EstadoBlackjack(soma, dealer, as_utilizavel)
                    memorias = [e["resultado"].agente.memoria for e in execucoes]
                    linhas.append({"algoritmo": nome, "as_utilizavel": as_utilizavel, "soma": soma,
                                   "dealer": dealer,
                                   "fracao_hit": statistics.mean(m.q(s, 1) > m.q(s, 0) for m in memorias),
                                   "v_medio": round(statistics.mean(max(m.q(s, 0), m.q(s, 1)) for m in memorias), 4)})
    escrever_csv(saida / "politica.csv", linhas)

    plt = carregar_plt()
    if plt:
        for campo, nome_fig, cmap, titulo in (("fracao_hit", "politica", "RdYlGn", "fração de sementes com hit"),
                                              ("v_medio", "valor", "viridis", "V(s) = max Q(s, a)")):
            fig, eixos = plt.subplots(2, len(treinos), figsize=(3.4 * len(treinos), 7), squeeze=False,
                                     constrained_layout=True)
            valores = [l[campo] for l in linhas]
            for j, nome in enumerate(treinos):
                for i, as_utilizavel in enumerate((0, 1)):
                    grelha = [[l[campo] for l in linhas if l["algoritmo"] == nome
                               and l["as_utilizavel"] == as_utilizavel and l["soma"] == soma]
                              for soma in range(12, 22)]
                    eixo = eixos[i][j]
                    imagem = eixo.imshow(grelha, origin="lower", cmap=cmap, aspect="auto",
                                         vmin=min(valores), vmax=max(valores),
                                         extent=(0.5, 10.5, 11.5, 21.5))
                    eixo.grid(False)
                    eixo.set(title=f"{nome}, {'com' if as_utilizavel else 'sem'} ás", xticks=range(1, 11),
                             yticks=range(12, 22))
                    if i == 1:
                        eixo.set_xlabel("carta do dealer")
                    if j == 0:
                        eixo.set_ylabel("soma do jogador")
            fig.colorbar(imagem, ax=eixos, shrink=0.6, label=titulo)
            fig.savefig(saida / f"{nome_fig}.png", bbox_inches="tight")
            fig.savefig(saida / f"{nome_fig}.pdf", bbox_inches="tight")
            plt.close(fig)


def treinar_cliff(classe, semente: int, episodios: int) -> dict:
    random.seed(semente)
    ambiente = AmbienteCliffWalking()
    agente = Agente(accoes_disponiveis=[0, 1, 2, 3], valor_inicial=0.0, epsilon=0.1)
    algoritmo = classe(agente.memoria, agente.seleccao_accao, alfa=0.1, gama=1.0)
    recompensas = []
    for _ in range(episodios):
        estado = ambiente.reiniciar()
        agente.atualizar_accoes(ambiente.accoes(estado))
        acao = agente.seleccao_accao.seleccionar_accao(estado)
        total, final = 0.0, False
        while not final:
            novo_estado, recompensa, final, _ = ambiente.passo(acao)
            total += recompensa
            proxima = None
            if not final:
                agente.atualizar_accoes(ambiente.accoes(novo_estado))
                proxima = agente.seleccao_accao.seleccionar_accao(novo_estado)
            algoritmo.aprender(estado, acao, recompensa, novo_estado, proxima, final)
            estado, acao = novo_estado, proxima
        recompensas.append(total)
    return {"recompensas": recompensas, "caminho": caminho_sofrego(agente.memoria),
            "quedas": ambiente.quedas_no_precipicio}


def caminho_sofrego(memoria, max_passos: int = 100) -> list[int]:
    ambiente = AmbienteCliffWalking()
    estado = ambiente.reiniciar()
    caminho = [estado]
    for _ in range(max_passos):
        acao = max(ambiente.ACCOES, key=lambda a: memoria.q(estado, a))
        estado, recompensa, final, _ = ambiente.passo(acao)
        caminho.append(estado)
        if final or recompensa == -100.0:
            break
    return caminho


def junto_ao_precipicio(caminho: list[int]) -> bool:
    return any(s + AmbienteCliffWalking.N_COLUNAS in AmbienteCliffWalking.PRECIPICIO for s in caminho)


def e6(sementes: int, episodios: int = 500) -> None:
    print(f"E6: SARSA vs Q-Learning no Cliff Walking, {episodios} episódios, {sementes} sementes")
    saida = pasta("e6_cliff_walking")
    algs = {"SARSA": SARSA, "Q-Learning": QLearning}
    execucoes = {nome: [treinar_cliff(classe, 42 + i, episodios) for i in range(sementes)]
                 for nome, classe in algs.items()}
    linhas = []
    for nome, lista in execucoes.items():
        medias, _ = curva_media(lista, "recompensas")
        linhas += [{"algoritmo": nome, "episodio": i + 1, "recompensa_media": round(m, 2)}
                   for i, m in enumerate(medias)]
    escrever_csv(saida / "curva.csv", linhas)
    resumo = []
    for nome, lista in execucoes.items():
        resumo.append({"algoritmo": nome,
                       "recompensa (últimos 100 ep.)": media_dp((statistics.mean(e["recompensas"][-100:]) for e in lista), 1),
                       "quedas no precipício": media_dp((e["quedas"] for e in lista), 1),
                       "passos do caminho sôfrego": media_dp((len(e["caminho"]) - 1 for e in lista), 1),
                       "caminhos junto ao precipício": f"{sum(junto_ao_precipicio(e['caminho']) for e in lista)}/{len(lista)}"})
    escrever_resumo(saida, "E6 - Cliff Walking: SARSA vs Q-Learning", resumo,
                    f"alfa = 0.1, gama = 1, epsilon = 0.1; {episodios} episódios; {sementes} sementes. "
                    "O caminho ótimo tem 13 passos e passa junto ao precipício.")

    plt = carregar_plt()
    if plt:
        fig, (e1_, e2_) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.2, 1]})
        for i, nome in enumerate(execucoes):
            m = [l["recompensa_media"] for l in linhas if l["algoritmo"] == nome]
            suave = [statistics.mean(m[max(0, k - 9):k + 1]) for k in range(len(m))]
            e1_.plot(range(1, len(m) + 1), suave, label=nome, color=f"C{i}")
        e1_.set(xlabel="episódio", ylabel="recompensa por episódio", ylim=(-120, 0),
                title="Recompensa durante o treino (média de 10 episódios)")
        e1_.legend(fontsize=8)
        n_l, n_c = AmbienteCliffWalking.N_LINHAS, AmbienteCliffWalking.N_COLUNAS
        grelha = [[1 if l * n_c + c in AmbienteCliffWalking.PRECIPICIO else 0 for c in range(n_c)] for l in range(n_l)]
        e2_.imshow(grelha, cmap="Greys", vmin=0, vmax=2)
        e2_.grid(False)
        for i, nome in enumerate(execucoes):
            caminho = execucoes[nome][0]["caminho"]
            xs = [s % n_c + (i - 0.5) * 0.15 for s in caminho]
            ys = [s // n_c + (i - 0.5) * 0.15 for s in caminho]
            e2_.plot(xs, ys, marker="o", markersize=3, label=nome, color=f"C{i}")
        e2_.text(0, 3, "S", ha="center", va="center", fontweight="bold")
        e2_.text(n_c - 1, 3, "G", ha="center", va="center", fontweight="bold")
        e2_.set(xticks=[], yticks=[], title="Caminho sôfrego aprendido (semente 42)")
        e2_.legend(fontsize=8, loc="upper right")
        guardar(plt, fig, saida, "cliff_walking")


def sem_final(classe):
    class TreinoSemFinal(classe):
        def criar_algoritmo(self, agente):
            algoritmo = super().criar_algoritmo(agente)
            if hasattr(algoritmo, "modelo"):
                actualizar = algoritmo.modelo.actualizar
                algoritmo.modelo.actualizar = lambda s, a, s_linha, r, final=False: actualizar(s, a, s_linha, r)
            else:
                actualizar = algoritmo.memoria_experiencia.actualizar
                algoritmo.memoria_experiencia.actualizar = lambda e: actualizar(e[:4] + (False,))
            return algoritmo
    return TreinoSemFinal


def e7(sementes: int, episodios: int) -> None:
    print("E7: Dyna-Q e QME com e sem estado final nas simulações")
    saida = pasta("e7_estado_final")
    treinos = treinos_blackjack(sementes, episodios)
    variantes = {}
    for nome in ("Dyna-Q", "QME"):
        variantes[f"{nome} (com final)"] = treinos[nome]
        variantes[f"{nome} (sem final)"] = [treinar_blackjack(sem_final(TREINOS[nome]), 42 + i, episodios)
                                            for i in range(sementes)]
    linhas, resumo = [], []
    for nome, execucoes in variantes.items():
        medias, _ = curva_media(execucoes, "max_q")
        linhas += [{"variante": nome, "episodio": (i + 1) * BLOCO, "max_q_medio": round(m, 4)}
                   for i, m in enumerate(medias)]
        resumo.append({"variante": nome,
                       "max Q final": media_dp(e["max_q"][-1] for e in execucoes),
                       "recompensa média (avaliação)": media_dp(
                           e["resultado"].recompensa_avaliacao / NUM_AVALIACAO for e in execucoes)})
    escrever_csv(saida / "max_q.csv", linhas)
    escrever_resumo(saida, "E7 - Tratamento do estado final nas simulações", resumo,
                    "A recompensa máxima de um jogo é 1.5; sem o estado final, Q(s, stick) é actualizado a partir de "
                    f"Q(s, .), porque o ambiente devolve s' = s. {sementes} sementes.")

    plt = carregar_plt()
    if plt:
        fig, eixo = plt.subplots(figsize=(8, 4))
        for i, nome in enumerate(variantes):
            sel = [l for l in linhas if l["variante"] == nome]
            eixo.plot([l["episodio"] for l in sel], [l["max_q_medio"] for l in sel], label=nome,
                      color=f"C{i // 2}", linestyle="-" if "com" in nome else "--")
        eixo.axhline(1.5, color="grey", linewidth=0.8)
        eixo.set(xlabel="episódio de treino", ylabel="max Q(s, a)", title="Valor Q máximo durante o treino")
        eixo.legend(fontsize=8)
        guardar(plt, fig, saida, "max_q")


EXPERIENCIAS = {"e1": e1, "e2": e2, "e3": e3, "e6": e6, "e7": e7}


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiências da Parte 2 para o relatório")
    parser.add_argument("--experiencia", nargs="+", choices=tuple(EXPERIENCIAS), default=list(EXPERIENCIAS))
    parser.add_argument("--sementes", type=int, default=10)
    parser.add_argument("--episodios", type=int, default=100_000)
    args = parser.parse_args()
    for nome in args.experiencia:
        inicio = time.perf_counter()
        if nome == "e6":
            e6(args.sementes)
        else:
            EXPERIENCIAS[nome](args.sementes, args.episodios)
        print(f"({nome} em {time.perf_counter() - inicio:.0f} s; resultados em {PASTA_RESULTADOS})\n")


if __name__ == "__main__":
    main()
