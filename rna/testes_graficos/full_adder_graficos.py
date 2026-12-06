"""Versão gráfica da aplicação somador completo (A + B + C_in): regista dados e gera gráficos.

Mesmos dados e parâmetros que full_adder.py (forma [3, 4, 2], tanh, α = 0.2, β = 0.5, ε_max = 0.05,
semente 42). Treina com as 8 combinações e testa com as 5 da demonstração.

    python full_adder_graficos.py
    python full_adder_graficos.py --hidden-size 2 --momentum 0
    python full_adder_graficos.py --graficos-de resultados/<pasta1> resultados/<pasta2>

Além dos gráficos comuns (curvas, saidas), gera tabela_verdade.png: as saídas da rede (Soma, C_out)
para as 8 combinações de entrada, comparadas com o valor certo.
"""
import itertools

import graficos_comum as gc

X_TREINO = [[0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1], [1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]]
Y_TREINO = [[0, 0], [1, 0], [1, 0], [0, 1], [1, 0], [0, 1], [0, 1], [1, 1]]
X_TESTE = [[0, 0, 0], [1, 0, 0], [0, 0, 1], [1, 1, 0], [1, 1, 1]]
Y_TESTE = [[0, 0], [1, 0], [1, 0], [0, 1], [1, 1]]


def grafico_tabela_verdade(plt, pasta, rede, config, previsoes):
    funcao = config["funcao_ativacao"]
    lim = gc.limiar(funcao)
    entradas = [list(e) for e in itertools.product([0, 1], repeat=3)]
    alvos = [[sum(e) % 2, int(sum(e) >= 2)] for e in entradas]           # Soma, C_out
    saidas = [rede.propagar(x) for x in gc.normalizar(entradas, funcao)]
    fig, eixo = plt.subplots(figsize=(4.6, 5))
    im = eixo.imshow(saidas, cmap="coolwarm", vmin=-1 if funcao == "TANH" else 0, vmax=1, aspect="auto")
    for i, (s, a) in enumerate(zip(saidas, alvos)):
        for k in range(2):
            certo = (s[k] >= lim) == bool(a[k])
            eixo.text(k, i, f"{s[k]:+.2f}\n(alvo {a[k]}) {'✓' if certo else '✗'}", ha="center", va="center",
                      fontsize=8, color="black" if certo else "darkred", fontweight="normal" if certo else "bold")
    eixo.set(xticks=[0, 1], xticklabels=["Soma", "C_out"], yticks=range(8),
             yticklabels=[f"A={a} B={b} Cin={c}" for a, b, c in entradas], title="tabela de verdade: saída da rede")
    eixo.grid(False)
    fig.colorbar(im, ax=eixo, label="saída")
    fig.tight_layout()
    gc.guardar(plt, fig, pasta, "tabela_verdade")


APLICACAO = gc.Aplicacao(
    nome="full_adder", X_treino=X_TREINO, Y_treino=Y_TREINO, X_teste=X_TESTE, Y_teste=Y_TESTE,
    forma=[3, 4, 2], funcao_ativacao="TANH", n_epocas=1000, erro_max=0.05,
    taxa_aprendizagem=0.2, momento=0.5, semente=42, nomes_saidas=["Soma", "C_out"],
    grafico_especifico=grafico_tabela_verdade)

if __name__ == "__main__":
    gc.main(APLICACAO, __doc__)
