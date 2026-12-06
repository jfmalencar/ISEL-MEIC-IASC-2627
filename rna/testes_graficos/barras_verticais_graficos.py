"""Versão gráfica da aplicação barras verticais (imagens 3x3): regista dados e gera gráficos.

Mesmos dados e parâmetros que barras_verticais.py (forma [9, 3, 1], sigmóide, α = 0.2, β = 0.5,
ε_max = 0.05). 6 exemplos de treino e 13 de teste, 7 deles não vistos no treino (generalização,
RNA-3 p. 36).

    python barras_verticais_graficos.py
    python barras_verticais_graficos.py --funcao-ativacao TANH --momentum 0
    python barras_verticais_graficos.py --graficos-de resultados/<pasta1> resultados/<pasta2>

Além dos gráficos comuns (curvas, saidas), gera:
    teste.png              as 13 imagens de teste com a saída da rede (verde = certo, vermelho = errado)
    neuronios_escondidos.png  os pesos de cada neurónio escondido desenhados como imagem 3x3
"""
import json

import graficos_comum as gc

X_TREINO = [[1, 0, 0, 1, 0, 0, 1, 0, 0], [0, 1, 0, 0, 1, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1, 0, 0, 1],
            [1, 1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1, 1, 1]]
Y_TREINO = [[1], [1], [1], [0], [0], [0]]
X_TESTE = [[1, 0, 0, 1, 0, 0, 1, 0, 0], [0, 1, 0, 0, 1, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1, 0, 0, 1],
           [1, 1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1, 1, 1],
           [0, 0, 0, 1, 0, 0, 1, 0, 0], [0, 1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1, 1],
           [0, 1, 0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 1, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1, 1, 0],
           [0, 0, 0, 0, 0, 0, 0, 0, 0]]
Y_TESTE = [[1], [1], [1], [0], [0], [0], [1], [0], [0], [1], [0], [0], [0]]


def _imagem(v):
    return [v[0:3], v[3:6], v[6:9]]


def grafico_barras(plt, pasta, rede, config, previsoes):
    vistas = {json.dumps(x) for x in X_TREINO}

    # Imagens de teste com a saída da rede
    fig, eixos = plt.subplots(1, len(previsoes), figsize=(1.25 * len(previsoes), 2.1))
    for eixo, p in zip(eixos, previsoes):
        entrada = json.loads(p["entrada"])
        eixo.imshow(_imagem(entrada), cmap="Greys", vmin=0, vmax=1)
        eixo.set_xticks([]); eixo.set_yticks([]); eixo.grid(False)
        cor = "green" if p["correto"] == "1" else "red"
        for lado in eixo.spines.values():
            lado.set_edgecolor(cor); lado.set_linewidth(3)
        novo = "" if p["entrada"] in vistas else "\n(novo)"
        eixo.set_title(f"#{p['indice']} alvo {json.loads(p['alvo'])[0]}\nsaída {json.loads(p['saida'])[0]:.2f}{novo}",
                       fontsize=7)
    fig.suptitle(f"{gc.titulo(config)} — conjunto de teste", fontsize=9)
    fig.tight_layout()
    gc.guardar(plt, fig, pasta, "teste")

    # Pesos dos neurónios escondidos como imagens 3x3
    escondidos = rede.camadas[1].neuronios
    saida = rede.camadas[2].neuronios[0]
    m = max(abs(w) for n in escondidos for w in n.pesos)
    fig, eixos = plt.subplots(1, len(escondidos), figsize=(3.0 * len(escondidos), 3.0), squeeze=False)
    for k, (eixo, n) in enumerate(zip(eixos[0], escondidos)):
        im = eixo.imshow(_imagem(n.pesos), cmap="coolwarm", vmin=-m, vmax=m)
        for i in range(3):
            for j in range(3):
                eixo.text(j, i, f"{n.pesos[3 * i + j]:.1f}", ha="center", va="center", fontsize=7)
        eixo.set_xticks([]); eixo.set_yticks([]); eixo.grid(False)
        eixo.set_title(f"neurónio {k + 1}\npendor {n.pendor:.2f}\npeso na saída {saida.pesos[k]:.2f}", fontsize=8)
    fig.colorbar(im, ax=list(eixos[0]), shrink=0.8, label="peso")
    fig.suptitle("o que cada neurónio escondido detecta (pesos das 9 entradas)", fontsize=9)
    gc.guardar(plt, fig, pasta, "neuronios_escondidos")


APLICACAO = gc.Aplicacao(
    nome="barras_verticais", X_treino=X_TREINO, Y_treino=Y_TREINO, X_teste=X_TESTE, Y_teste=Y_TESTE,
    forma=[9, 3, 1], funcao_ativacao="SIGMOID", n_epocas=1000, erro_max=0.05,
    taxa_aprendizagem=0.2, momento=0.5, semente=42, nomes_saidas=["barra vertical"],
    grafico_especifico=grafico_barras)

if __name__ == "__main__":
    gc.main(APLICACAO, __doc__)
