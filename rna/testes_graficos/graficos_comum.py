"""Funções comuns às versões gráficas das aplicações de teste (xor, full_adder, barras_verticais).

Não altera a biblioteca: treina uma época de cada vez (rede.treinar com n_epocas=1), o que dá o
mesmo resultado que treinar várias épocas de uma vez, e mede a rede no fim de cada época.
O treino pára pelo mesmo critério do treinar: erro da época (máximo dos erros por amostra,
RNA-3 p. 44) menor ou igual a ε_max.

Ficheiros gravados na pasta de cada execução:
    configuracao.json   parâmetros e resultado (épocas, convergiu)
    epocas.csv          uma linha por época: erro (critério, treino, teste) e exatidão
    saidas.csv          saída da rede para cada exemplo de teste, em cada época
    previsoes.csv       resultado final para cada exemplo de teste
    pesos.json          pesos e pendores finais de cada camada densa
    curvas.png/.pdf     erro e exatidão por época
    saidas.png/.pdf     evolução da saída para cada exemplo de teste
    + o gráfico específico de cada aplicação
Comparação de execuções (--graficos-de com várias pastas): comparacao.png/.pdf

Requer matplotlib (pip install matplotlib) para os gráficos; sem ele, os ficheiros de dados são gravados na mesma.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import sys

# Implementação da rede (classes) na pasta rna/rede
RNA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RNA / "rede"))

from funcao_ativacao import FuncaoAtivacaoEnum
from rede_neuronal import RedeNeuronal

PASTA_RESULTADOS = Path(__file__).with_name("resultados")


@dataclass
class Aplicacao:
    """Dados e parâmetros por omissão de uma aplicação de teste (os mesmos da demonstração)."""
    nome: str
    X_treino: list
    Y_treino: list
    X_teste: list
    Y_teste: list
    forma: list[int]
    funcao_ativacao: str
    n_epocas: int = 1000
    erro_max: float = 0.05
    taxa_aprendizagem: float = 0.2
    momento: float = 0.5
    semente: int = 42
    nomes_saidas: list[str] = field(default_factory=list)
    # gráfico próprio da aplicação: f(plt, pasta, rede, configuracao, previsoes)
    grafico_especifico: Callable | None = None


# ---------------------------------------------------------------------------------------------
# Utilitários
# ---------------------------------------------------------------------------------------------
def normalizar(dados, funcao_ativacao: str):
    """Como nas demonstrações: com TANH, os valores 0/1 passam para -1/1."""
    if funcao_ativacao.upper() == "TANH":
        return [[2.0 * v - 1 for v in amostra] for amostra in dados]
    return dados


def limiar(funcao_ativacao: str) -> float:
    """Limiar de decisão: 0 para tanh (saídas em [-1, 1]), 0.5 para sigmóide (saídas em [0, 1])."""
    return 0.0 if funcao_ativacao.upper() == "TANH" else 0.5


def classe(saida, lim: float) -> list[int]:
    return [1 if v >= lim else 0 for v in saida]


def erro_amostra(saida, y) -> float:
    """Erro usado em RedeNeuronal.adaptar: ε = (1/K) Σ (y_N − y)²."""
    return sum((a - b) ** 2 for a, b in zip(saida, y)) / len(y)


def escrever_csv(caminho: Path, linhas: list[dict]) -> None:
    with caminho.open("w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)


def ler_csv(caminho: Path) -> list[dict]:
    with caminho.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def reconstruir_rede(pasta: Path) -> RedeNeuronal:
    """Rede com os pesos finais gravados em pesos.json (para refazer gráficos sem treinar)."""
    config = json.loads((pasta / "configuracao.json").read_text(encoding="utf-8"))
    rede = RedeNeuronal(config["forma"], FuncaoAtivacaoEnum[config["funcao_ativacao"]].value)
    pesos = json.loads((pasta / "pesos.json").read_text(encoding="utf-8"))
    for camada, pesos_camada in zip(rede.camadas[1:], pesos):
        for neuronio, p in zip(camada.neuronios, pesos_camada):
            neuronio.pesos = list(p["w"])
            neuronio.pendor = p["b"]
    return rede


# ---------------------------------------------------------------------------------------------
# Treino com registo por época
# ---------------------------------------------------------------------------------------------
def treinar_e_registar(app: Aplicacao, args) -> Path:
    funcao = args.funcao_ativacao
    forma = [app.forma[0], args.hidden_size, app.forma[-1]]
    lim = limiar(funcao)
    X, Y = normalizar(app.X_treino, funcao), normalizar(app.Y_treino, funcao)
    Xt, Yt = normalizar(app.X_teste, funcao), normalizar(app.Y_teste, funcao)
    classes_teste = [list(map(int, y)) for y in app.Y_teste]       # alvos originais 0/1
    classes_treino = [list(map(int, y)) for y in app.Y_treino]

    nome = (f"{app.nome}_h{args.hidden_size}_{funcao.lower()}_a{args.learning_rate:g}"
            f"_b{args.momentum:g}_s{args.seed}")
    pasta = Path(args.saida) if args.saida else PASTA_RESULTADOS / nome
    pasta.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    rede = RedeNeuronal(forma=forma, phi=FuncaoAtivacaoEnum[funcao].value)
    print(f"{nome}: forma {forma}, até {args.epochs} épocas ou erro <= {args.erro_max}")

    linhas_epocas, linhas_saidas = [], []
    convergiu = False
    for epoca in range(1, args.epochs + 1):
        # Uma época de treino; o treinar imprime o erro da época (critério de paragem), que é lido aqui
        consola = io.StringIO()
        with contextlib.redirect_stdout(consola):
            rede.treinar(X, Y, 1, args.erro_max, args.learning_rate, args.momentum)
        numeros = re.findall(r"\d+\.\d+", consola.getvalue())
        erro_criterio = float(numeros[0]) if numeros else float("nan")

        saidas_treino = rede.prever(X)
        saidas_teste = rede.prever(Xt)
        linhas_epocas.append({
            "epoca": epoca,
            "erro_criterio": erro_criterio,
            "erro_treino": sum(erro_amostra(s, y) for s, y in zip(saidas_treino, Y)) / len(Y),
            "erro_teste": sum(erro_amostra(s, y) for s, y in zip(saidas_teste, Yt)) / len(Yt),
            "exatidao_treino": sum(classe(s, lim) == c for s, c in zip(saidas_treino, classes_treino)) / len(Y),
            "exatidao_teste": sum(classe(s, lim) == c for s, c in zip(saidas_teste, classes_teste)) / len(Yt),
        })
        for i, s in enumerate(saidas_teste):
            linha = {"epoca": epoca, "indice": i}
            linha.update({f"saida_{k}": round(v, 6) for k, v in enumerate(s)})
            linha.update({f"alvo_{k}": v for k, v in enumerate(classes_teste[i])})
            linhas_saidas.append(linha)

        if erro_criterio <= args.erro_max:
            convergiu = True
            break

    ultima = linhas_epocas[-1]
    print(f"  {'convergiu' if convergiu else 'não convergiu'} em {len(linhas_epocas)} épocas; "
          f"erro {ultima['erro_criterio']:.4f}, exatidão treino {ultima['exatidao_treino']:.0%}, "
          f"teste {ultima['exatidao_teste']:.0%}")

    previsoes = []
    for i, (x, s) in enumerate(zip(app.X_teste, rede.prever(Xt))):
        previsoes.append({"indice": i, "entrada": json.dumps(x), "alvo": json.dumps(classes_teste[i]),
                          "saida": json.dumps([round(v, 4) for v in s]),
                          "classe_prevista": json.dumps(classe(s, lim)),
                          "correto": int(classe(s, lim) == classes_teste[i])})

    configuracao = {
        "nome": nome, "aplicacao": app.nome, "forma": forma, "funcao_ativacao": funcao,
        "taxa_aprendizagem": args.learning_rate, "momento": args.momentum, "erro_max": args.erro_max,
        "max_epocas": args.epochs, "semente": args.seed, "n_treino": len(X), "n_teste": len(Xt),
        "epocas": len(linhas_epocas), "convergiu": convergiu, "nomes_saidas": app.nomes_saidas,
    }
    (pasta / "configuracao.json").write_text(json.dumps(configuracao, indent=2, ensure_ascii=False), encoding="utf-8")
    escrever_csv(pasta / "epocas.csv", linhas_epocas)
    escrever_csv(pasta / "saidas.csv", linhas_saidas)
    escrever_csv(pasta / "previsoes.csv", previsoes)
    pesos = [[{"w": n.pesos, "b": n.pendor} for n in c.neuronios] for c in rede.camadas[1:]]
    (pasta / "pesos.json").write_text(json.dumps(pesos), encoding="utf-8")

    gerar_graficos(app, pasta, rede)
    print(f"Resultados em: {pasta}")
    return pasta


# ---------------------------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------------------------
def carregar_plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
        return plt
    except ImportError:
        print("matplotlib não está instalado (pip install matplotlib): gráficos não gerados.")
        return None


def guardar(plt, fig, pasta: Path, nome: str):
    for ext in ("png", "pdf"):
        fig.savefig(pasta / f"{nome}.{ext}", bbox_inches="tight")
    plt.close(fig)


def _epocas_inteiras(plt, *eixos):
    from matplotlib.ticker import MaxNLocator
    for eixo in eixos:
        eixo.xaxis.set_major_locator(MaxNLocator(integer=True))


def titulo(config) -> str:
    return (f"{config['aplicacao']}: forma {config['forma']}, {config['funcao_ativacao'].lower()}, "
            f"α = {config['taxa_aprendizagem']:g}, β = {config['momento']:g}, semente {config['semente']}")


def gerar_graficos(app: Aplicacao, pasta: Path, rede: RedeNeuronal | None = None):
    plt = carregar_plt()
    if plt is None:
        return
    config = json.loads((pasta / "configuracao.json").read_text(encoding="utf-8"))
    epocas = ler_csv(pasta / "epocas.csv")
    saidas = ler_csv(pasta / "saidas.csv")
    previsoes = ler_csv(pasta / "previsoes.csv")
    if rede is None:
        rede = reconstruir_rede(pasta)
    ep = [int(l["epoca"]) for l in epocas]

    # 1. Curvas de erro e exatidão
    fig, (e1, e2) = plt.subplots(1, 2, figsize=(11, 3.8))
    e1.plot(ep, [float(l["erro_criterio"]) for l in epocas], label="critério (máx. durante a época)")
    e1.plot(ep, [float(l["erro_treino"]) for l in epocas], label="treino (média, fim da época)")
    e1.plot(ep, [float(l["erro_teste"]) for l in epocas], label="teste (média, fim da época)")
    e1.axhline(config["erro_max"], color="k", ls="--", lw=0.8, label="ε_max")
    e1.set(xlabel="época", ylabel="erro  (1/K)Σ(yᴺ−y)²", yscale="log", title="erro")
    e1.legend(fontsize=8)
    e2.plot(ep, [float(l["exatidao_treino"]) for l in epocas], label="treino")
    e2.plot(ep, [float(l["exatidao_teste"]) for l in epocas], label="teste")
    e2.set(xlabel="época", ylabel="exatidão", ylim=(-0.02, 1.02), title="exatidão")
    e2.legend(fontsize=8)
    _epocas_inteiras(plt, e1, e2)
    estado = "convergiu" if config["convergiu"] else "não convergiu"
    fig.suptitle(f"{titulo(config)} — {estado} em {config['epocas']} épocas", fontsize=10)
    fig.tight_layout()
    guardar(plt, fig, pasta, "curvas")

    # 2. Evolução da saída para cada exemplo de teste
    n_saidas = config["forma"][-1]
    nomes = config.get("nomes_saidas") or [f"saída {k}" for k in range(n_saidas)]
    lim = limiar(config["funcao_ativacao"])
    fig, eixos = plt.subplots(1, n_saidas, figsize=(5.5 * n_saidas, 3.8), squeeze=False)
    indices = sorted({int(l["indice"]) for l in saidas})
    for k, eixo in enumerate(eixos[0]):
        for i in indices:
            linhas = [l for l in saidas if int(l["indice"]) == i]
            alvo = int(linhas[0][f"alvo_{k}"])
            eixo.plot([int(l["epoca"]) for l in linhas], [float(l[f"saida_{k}"]) for l in linhas],
                      color="tab:red" if alvo else "tab:blue", alpha=0.8,
                      label=f"#{i}" if len(indices) <= 8 else None)
        eixo.axhline(lim, color="k", ls="--", lw=0.8)
        eixo.set(xlabel="época", ylabel="saída da rede", title=f"{nomes[k]}  (vermelho: alvo 1, azul: alvo 0)")
        if len(indices) <= 8:
            eixo.legend(fontsize=7, ncol=2, loc="best", framealpha=0.6)
        _epocas_inteiras(plt, eixo)
    fig.suptitle(f"{titulo(config)} — saída por exemplo de teste", fontsize=10)
    fig.tight_layout()
    guardar(plt, fig, pasta, "saidas")

    # 3. Gráfico específico da aplicação
    if app.grafico_especifico:
        app.grafico_especifico(plt, pasta, rede, config, previsoes)


def gerar_comparacao(pastas: list[Path], saida: Path):
    """Curvas de várias execuções sobrepostas (ex.: β = 0 vs 0.5, 2 vs 4 neurónios escondidos)."""
    plt = carregar_plt()
    if plt is None:
        return
    saida.mkdir(parents=True, exist_ok=True)
    fig, (e1, e2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for pasta in pastas:
        c = json.loads((pasta / "configuracao.json").read_text(encoding="utf-8"))
        epocas = ler_csv(pasta / "epocas.csv")
        ep = [int(l["epoca"]) for l in epocas]
        rotulo = (f"forma {c['forma']}, {c['funcao_ativacao'].lower()}, α={c['taxa_aprendizagem']:g}, "
                  f"β={c['momento']:g}, s={c['semente']}")
        linha, = e1.plot(ep, [float(l["erro_criterio"]) for l in epocas], label=rotulo)
        e2.plot(ep, [float(l["exatidao_teste"]) for l in epocas], color=linha.get_color())
    e1.axhline(c["erro_max"], color="k", ls="--", lw=0.8)
    e1.set(xlabel="época", ylabel="erro (critério)", yscale="log", title="erro de treino da época")
    e2.set(xlabel="época", ylabel="exatidão no teste", ylim=(-0.02, 1.02), title="exatidão no teste")
    e1.legend(fontsize=7)
    _epocas_inteiras(plt, e1, e2)
    fig.tight_layout()
    guardar(plt, fig, saida, "comparacao")
    print(f"Comparação em: {saida / 'comparacao.png'}")


# ---------------------------------------------------------------------------------------------
# Linha de comandos
# ---------------------------------------------------------------------------------------------
def main(app: Aplicacao, descricao: str) -> None:
    parser = argparse.ArgumentParser(description=descricao, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=app.n_epocas, help="número máximo de épocas")
    parser.add_argument("--erro-max", type=float, default=app.erro_max, help="erro máximo (critério de paragem)")
    parser.add_argument("--learning-rate", type=float, default=app.taxa_aprendizagem, help="taxa de aprendizagem α")
    parser.add_argument("--momentum", type=float, default=app.momento, help="factor de momento β")
    parser.add_argument("--hidden-size", type=int, default=app.forma[1], help="neurónios da camada escondida")
    parser.add_argument("--funcao-ativacao", choices=["TANH", "SIGMOID"], default=app.funcao_ativacao)
    parser.add_argument("--seed", type=int, default=app.semente)
    parser.add_argument("--saida", help="pasta de resultados (por omissão resultados/<nome da execução>, junto deste script)")
    parser.add_argument("--graficos-de", nargs="+", metavar="PASTA",
                        help="não treina: refaz os gráficos destas execuções e, se forem várias, compara-as")
    args = parser.parse_args()

    if args.graficos_de:
        pastas = [Path(p) for p in args.graficos_de]
        for pasta in pastas:
            gerar_graficos(app, pasta)
        if len(pastas) > 1:
            gerar_comparacao(pastas, Path(args.saida) if args.saida else PASTA_RESULTADOS / f"comparacao_{app.nome}")
        return
    if args.epochs <= 0 or args.hidden_size <= 0:
        parser.error("epochs e hidden-size devem ser positivos.")
    treinar_e_registar(app, args)
