"""Versão gráfica da aplicação XOR: regista dados de execução e gera gráficos para o relatório.

Mesmos dados e parâmetros que xor.py (forma [2, 2, 1], tanh, α = 0.2, β = 0.5, ε_max = 0.05).

    python xor_graficos.py                                   # treinar e gerar gráficos
    python xor_graficos.py --hidden-size 4 --momentum 0      # outra configuração
    python xor_graficos.py --graficos-de resultados/<pasta1> resultados/<pasta2>   # comparar

Além dos gráficos comuns (curvas, saidas), gera fronteira.png: a saída da rede em todo o plano das
entradas, com os 4 exemplos e a recta definida por cada neurónio escondido (RNA-2 p. 22-27).
"""
import json

import graficos_comum as gc

X = [[0, 0], [0, 1], [1, 0], [1, 1]]
Y = [[0], [1], [1], [0]]


def grafico_fronteira(plt, pasta, rede, config, previsoes):
    tanh = config["funcao_ativacao"] == "TANH"
    lo, hi = (-1.6, 1.6) if tanh else (-0.6, 1.6)
    n = 80
    eixo_x = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
    grelha = [[rede.propagar([x1, x2])[0] for x1 in eixo_x] for x2 in eixo_x]
    fig, eixo = plt.subplots(figsize=(4.8, 4.2))
    im = eixo.imshow(grelha, origin="lower", extent=(lo, hi, lo, hi), cmap="coolwarm",
                     vmin=-1 if tanh else 0, vmax=1, aspect="auto")
    eixo.contour(eixo_x, eixo_x, grelha, levels=[gc.limiar(config["funcao_ativacao"])], colors="k", linewidths=1.5)
    for x, y in zip(gc.normalizar(X, config["funcao_ativacao"]), Y):
        eixo.scatter(*x, s=120, c="tab:red" if y[0] else "tab:blue", edgecolors="k", zorder=3)
    for k, neuronio in enumerate(rede.camadas[1].neuronios, start=1):
        (w1, w2), b = neuronio.pesos, neuronio.pendor
        if abs(w2) > 1e-9:
            eixo.plot([lo, hi], [-(w1 * lo + b) / w2, -(w1 * hi + b) / w2], ls="--", lw=1, label=f"neurónio escondido {k}")
    eixo.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="x₁", ylabel="x₂",
             title="saída da rede e fronteira de decisão (preto)")
    eixo.grid(False)
    eixo.legend(fontsize=7, loc="upper center")
    fig.colorbar(im, ax=eixo, label="saída")
    fig.tight_layout()
    gc.guardar(plt, fig, pasta, "fronteira")


APLICACAO = gc.Aplicacao(
    nome="xor", X_treino=X, Y_treino=Y, X_teste=X, Y_teste=Y,
    forma=[2, 2, 1], funcao_ativacao="TANH", n_epocas=1000, erro_max=0.05,
    taxa_aprendizagem=0.2, momento=0.5, semente=42, nomes_saidas=["x₁ XOR x₂"],
    grafico_especifico=grafico_fronteira)

if __name__ == "__main__":
    gc.main(APLICACAO, __doc__)
