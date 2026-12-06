"""Versão da aplicação MNIST que regista dados de execução e gera gráficos para o relatório.

Não altera a biblioteca nem mnist.py: reutiliza as funções de mnist.py e treina uma época de
cada vez (rede.treinar com n_epocas=1), medindo a rede no fim de cada época.

Executar dentro da pasta TP/rna/testes_graficos:

    # treinar, gravar dados e gerar gráficos
    python mnist_graficos.py --train-size 1000 --test-size 500 --epochs 10 --hidden-size 32

    # voltar a gerar os gráficos de execuções já feitas e compará-las (sem treinar)
    python mnist_graficos.py --graficos-de resultados/mnist_h16_a0.1_b0.5_s42 \
        resultados/mnist_h32_a0.1_b0.5_s42

Ficheiros gravados na pasta de saída:
    configuracao.json   parâmetros da execução
    epocas.csv          uma linha por época (erro e exatidão em treino e teste, duração)
    previsoes.csv       uma linha por imagem de teste no fim do treino
    curvas.png/.pdf     erro e exatidão por época
    confusao.png/.pdf   matriz de confusão no conjunto de teste
    erros.png/.pdf      exemplos de imagens mal classificadas
Na comparação (--graficos-de): comparacao.png/.pdf na pasta --saida.

Requer matplotlib (pip install matplotlib) para os gráficos; sem ele, os CSV são gravados na mesma.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import random
import re
import time
from pathlib import Path

import sys

# Implementação da rede (classes) na pasta rna/rede e aplicação mnist em rna/testes
RNA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RNA / "rede"))
sys.path.insert(0, str(RNA / "testes"))

from funcao_ativacao import FuncaoAtivacaoEnum
from mnist import _localizar_ficheiro, avaliar, carregar_imagens, carregar_rotulos, classe_prevista
from rede_neuronal import RedeNeuronal

PASTA_MNIST = RNA / "mnist"
PASTA_RESULTADOS = Path(__file__).with_name("resultados")


# ---------------------------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------------------------
def carregar_dados(n_treino: int, n_teste: int):
    """Mesmo carregamento que mnist.py: pixels em [0, 1] e rótulos one-hot."""
    ficheiros = {
        "imagens_treino": ("train-images.idx3-ubyte", "train-images-idx3-ubyte"),
        "rotulos_treino": ("train-labels.idx1-ubyte", "train-labels-idx1-ubyte"),
        "imagens_teste": ("t10k-images.idx3-ubyte", "t10k-images-idx3-ubyte"),
        "rotulos_teste": ("t10k-labels.idx1-ubyte", "t10k-labels-idx1-ubyte"),
    }
    f = {chave: _localizar_ficheiro(PASTA_MNIST, nomes) for chave, nomes in ficheiros.items()}
    return (carregar_imagens(f["imagens_treino"], n_treino), carregar_rotulos(f["rotulos_treino"], n_treino),
            carregar_imagens(f["imagens_teste"], n_teste), carregar_rotulos(f["rotulos_teste"], n_teste))


def erro_medio(rede: RedeNeuronal, X, Y) -> float:
    """Média, sobre as amostras, do erro usado em RedeNeuronal.adaptar: ε = (1/K) Σ (y_N − y)²."""
    total = 0.0
    for saida, y in zip(rede.prever(X), Y):
        total += sum((a - b) ** 2 for a, b in zip(saida, y)) / len(y)
    return total / len(Y)


def escrever_csv(caminho: Path, linhas: list[dict]) -> None:
    with caminho.open("w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)


def ler_csv(caminho: Path) -> list[dict]:
    with caminho.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------------------------
# Treino com registo por época
# ---------------------------------------------------------------------------------------------
def treinar_e_registar(args) -> Path:
    random.seed(args.seed)
    X_treino, Y_treino, X_teste, Y_teste = carregar_dados(args.train_size, args.test_size)

    nome = f"mnist_h{args.hidden_size}_a{args.learning_rate:g}_b{args.momentum:g}_s{args.seed}"
    pasta = Path(args.saida) if args.saida else PASTA_RESULTADOS / nome
    pasta.mkdir(parents=True, exist_ok=True)
    configuracao = {
        "nome": nome, "forma": [28 * 28, args.hidden_size, 10], "funcao_ativacao": "SIGMOID",
        "taxa_aprendizagem": args.learning_rate, "momento": args.momentum, "epocas": args.epochs,
        "n_treino": len(X_treino), "n_teste": len(X_teste), "semente": args.seed,
    }
    (pasta / "configuracao.json").write_text(json.dumps(configuracao, indent=2, ensure_ascii=False),
                                              encoding="utf-8")

    rede = RedeNeuronal(forma=configuracao["forma"], phi=FuncaoAtivacaoEnum.SIGMOID.value)
    print(f"{nome}: treino {len(X_treino)}, teste {len(X_teste)}, {args.epochs} épocas")

    linhas = []
    for epoca in range(1, args.epochs + 1):
        inicio = time.perf_counter()
        # Uma época de treino (o momento continua guardado nos neurónios entre chamadas).
        # O treinar imprime o erro da época (máximo dos erros por amostra, RNA-3 p. 44); é guardado aqui.
        consola = io.StringIO()
        with contextlib.redirect_stdout(consola):
            rede.treinar(X_treino, Y_treino, 1, 0.0, args.learning_rate, args.momentum)
        duracao = time.perf_counter() - inicio
        numeros = re.findall(r"\d+\.\d+", consola.getvalue())
        linha = {
            "epoca": epoca,
            "erro_max_durante_epoca": float(numeros[0]) if numeros else "",
            "erro_treino": erro_medio(rede, X_treino, Y_treino),
            "erro_teste": erro_medio(rede, X_teste, Y_teste),
            "exatidao_treino": avaliar(rede, X_treino, Y_treino),
            "exatidao_teste": avaliar(rede, X_teste, Y_teste),
            "duracao_treino_s": round(duracao, 3),
        }
        linhas.append(linha)
        print(f"  época {epoca}: erro teste {linha['erro_teste']:.4f}, "
              f"exatidão treino {linha['exatidao_treino']:.1%}, teste {linha['exatidao_teste']:.1%} "
              f"({duracao:.1f} s)")
    escrever_csv(pasta / "epocas.csv", linhas)

    previsoes = []
    for i, (x, y) in enumerate(zip(X_teste, Y_teste)):
        saida = rede.propagar(x)
        real, prevista = classe_prevista(y), classe_prevista(saida)
        previsoes.append({"indice": i, "classe_real": real, "classe_prevista": prevista,
                          "correto": int(real == prevista), "saida_maxima": round(max(saida), 4)})
    escrever_csv(pasta / "previsoes.csv", previsoes)

    gerar_graficos(pasta, X_teste)
    print(f"Resultados em: {pasta}")
    return pasta


# ---------------------------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------------------------
def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator
        plt.MaxNLocator = MaxNLocator
        plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
        return plt
    except ImportError:
        print("matplotlib não está instalado (pip install matplotlib): gráficos não gerados.")
        return None


def _guardar(plt, fig, pasta: Path, nome: str):
    for ext in ("png", "pdf"):
        fig.savefig(pasta / f"{nome}.{ext}", bbox_inches="tight")
    plt.close(fig)


def gerar_graficos(pasta: Path, X_teste=None):
    """Curvas, matriz de confusão e exemplos de erros de uma execução já gravada."""
    plt = _plt()
    if plt is None:
        return
    config = json.loads((pasta / "configuracao.json").read_text(encoding="utf-8"))
    epocas = ler_csv(pasta / "epocas.csv")
    previsoes = ler_csv(pasta / "previsoes.csv")
    titulo = (f"camada escondida {config['forma'][1]}, α = {config['taxa_aprendizagem']:g}, "
              f"β = {config['momento']:g}, {config['n_treino']} imagens de treino")
    ep = [int(l["epoca"]) for l in epocas]

    # 1. Curvas de erro e exatidão
    fig, (e1, e2) = plt.subplots(1, 2, figsize=(11, 3.8))
    e1.plot(ep, [float(l["erro_treino"]) for l in epocas], marker="o", label="treino")
    e1.plot(ep, [float(l["erro_teste"]) for l in epocas], marker="o", label="teste")
    e1.set(xlabel="época", ylabel="erro médio  (1/K)Σ(yᴺ−y)²", title="erro")
    e1.legend()
    e2.plot(ep, [float(l["exatidao_treino"]) for l in epocas], marker="o", label="treino")
    e2.plot(ep, [float(l["exatidao_teste"]) for l in epocas], marker="o", label="teste")
    e2.set(xlabel="época", ylabel="exatidão", ylim=(0, 1), title="exatidão")
    e2.legend()
    for eixo in (e1, e2):
        eixo.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    fig.suptitle(titulo, fontsize=10)
    fig.tight_layout()
    _guardar(plt, fig, pasta, "curvas")

    # 2. Matriz de confusão (contagens; cor normalizada por linha)
    cm = [[0] * 10 for _ in range(10)]
    for l in previsoes:
        cm[int(l["classe_real"])][int(l["classe_prevista"])] += 1
    norm = [[v / max(sum(linha), 1) for v in linha] for linha in cm]
    fig, eixo = plt.subplots(figsize=(5.5, 4.8))
    im = eixo.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            if cm[i][j]:
                eixo.text(j, i, cm[i][j], ha="center", va="center", fontsize=7,
                          color="white" if norm[i][j] > 0.5 else "black")
    exatidao = sum(int(l["correto"]) for l in previsoes) / len(previsoes)
    eixo.set(xticks=range(10), yticks=range(10), xlabel="classe prevista", ylabel="classe real",
             title=f"matriz de confusão (exatidão {exatidao:.1%})")
    eixo.grid(False)
    fig.colorbar(im, ax=eixo, label="fracção da classe real")
    _guardar(plt, fig, pasta, "confusao")

    # 3. Exemplos mal classificados
    if X_teste is None:
        _, _, X_teste, _ = carregar_dados(1, config["n_teste"])
    errados = [l for l in previsoes if l["correto"] == "0"][:24]
    if errados:
        colunas = 8
        linhas_fig = (len(errados) + colunas - 1) // colunas
        fig, eixos = plt.subplots(linhas_fig, colunas, figsize=(1.4 * colunas, 1.7 * linhas_fig), squeeze=False)
        for eixo in eixos.flat:
            eixo.axis("off")
        for eixo, l in zip(eixos.flat, errados):
            pixels = X_teste[int(l["indice"])]
            eixo.imshow([pixels[r * 28:(r + 1) * 28] for r in range(28)], cmap="gray_r")
            eixo.set_title(f"real {l['classe_real']} → {l['classe_prevista']}", fontsize=8)
        fig.suptitle("exemplos mal classificados (conjunto de teste)", fontsize=10)
        fig.tight_layout()
        _guardar(plt, fig, pasta, "erros")


def gerar_comparacao(pastas: list[Path], saida: Path):
    """Curvas de várias execuções sobrepostas (ex.: camada escondida 16 vs 32, β = 0 vs 0.5)."""
    plt = _plt()
    if plt is None:
        return
    saida.mkdir(parents=True, exist_ok=True)
    fig, (e1, e2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for pasta in pastas:
        c = json.loads((pasta / "configuracao.json").read_text(encoding="utf-8"))
        epocas = ler_csv(pasta / "epocas.csv")
        ep = [int(l["epoca"]) for l in epocas]
        rotulo = (f"h={c['forma'][1]}, α={c['taxa_aprendizagem']:g}, β={c['momento']:g}, "
                  f"n={c['n_treino']}, s={c['semente']}")
        linha, = e1.plot(ep, [float(l["erro_teste"]) for l in epocas], marker="o", label=rotulo)
        e2.plot(ep, [float(l["exatidao_teste"]) for l in epocas], marker="o", color=linha.get_color(), label=rotulo)
        e2.plot(ep, [float(l["exatidao_treino"]) for l in epocas], ls="--", color=linha.get_color())
    e1.set(xlabel="época", ylabel="erro médio no teste", title="erro no teste")
    e2.set(xlabel="época", ylabel="exatidão", ylim=(0, 1), title="exatidão (— teste, -- treino)")
    e1.legend(fontsize=7)
    for eixo in (e1, e2):
        eixo.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    fig.tight_layout()
    _guardar(plt, fig, saida, "comparacao")
    print(f"Comparação em: {saida / 'comparacao.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-size", type=int, default=1000)
    parser.add_argument("--test-size", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.5)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--saida", help="pasta de resultados (por omissão resultados/<nome da execução>, junto deste script)")
    parser.add_argument("--graficos-de", nargs="+", metavar="PASTA",
                        help="não treina: refaz os gráficos destas execuções e, se forem várias, compara-as")
    args = parser.parse_args()

    if args.graficos_de:
        pastas = [Path(p) for p in args.graficos_de]
        for pasta in pastas:
            gerar_graficos(pasta)
        if len(pastas) > 1:
            gerar_comparacao(pastas, Path(args.saida) if args.saida else PASTA_RESULTADOS / "comparacao")
        return

    if args.train_size <= 0 or args.test_size <= 0 or args.epochs <= 0:
        parser.error("train-size, test-size e epochs devem ser positivos.")
    treinar_e_registar(args)


if __name__ == "__main__":
    main()
