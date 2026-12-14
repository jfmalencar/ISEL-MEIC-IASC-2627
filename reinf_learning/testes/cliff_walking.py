import random
import sys
from pathlib import Path

# Implementação da aprendizagem por reforço na pasta reinf_learning/aprendizagem
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aprendizagem"))

from agente import Agente
from cliff_walking_ambiente import AmbienteCliffWalking
from q_learning import QLearning


SIMBOLOS = {
    0: "^",
    1: ">",
    2: "v",
    3: "<",
}


def treinar(classe, num_episodios: int = 750, semente: int = 42):
    random.seed(semente)
    ambiente = AmbienteCliffWalking()
    agente = Agente(accoes_disponiveis=[0, 1, 2, 3], valor_inicial=0.0, epsilon=0.1)
    algoritmo = classe(agente.memoria, agente.seleccao_accao, alfa=0.1, gama=1.0)
    recompensas, passos = [], []
    for _ in range(num_episodios):
        estado = ambiente.reiniciar()
        acao = agente.seleccao_accao.seleccionar_accao(estado)
        total, n, final = 0.0, 0, False
        while not final:
            novo_estado, recompensa, final = ambiente.passo(acao)
            total += recompensa
            n += 1
            proxima = None if final else agente.seleccao_accao.seleccionar_accao(novo_estado)
            algoritmo.aprender(estado, acao, recompensa, novo_estado, proxima, final)
            estado, acao = novo_estado, proxima
        recompensas.append(total)
        passos.append(n)
    return agente, ambiente, recompensas, passos


def caminho_sofrego(memoria, max_passos: int = 100) -> list[int]:
    ambiente = AmbienteCliffWalking()
    estado = ambiente.reiniciar()
    caminho = [estado]
    for _ in range(max_passos):
        acao = max(ambiente.ACCOES, key=lambda a: memoria.q(estado, a))
        estado, recompensa, final = ambiente.passo(acao)
        caminho.append(estado)
        if final or recompensa == -100.0:
            break
    return caminho


def executar_teste_cliff_walking() -> None:
    num_episodios = 750
    print(
        "--- A iniciar o treino do agente no Cliff Walking "
        f"({num_episodios} episodios) ---"
    )
    agente, ambiente, recompensas, passos = treinar(QLearning, num_episodios)

    print("Treino concluido!")
    print(f"Recompensa media por episodio: {sum(recompensas) / num_episodios:.2f}")
    print(f"Passos medios por episodio: {sum(passos) / num_episodios:.2f}")
    print(f"Quedas no precipicio: {ambiente.quedas_no_precipicio}")
    imprimir_politica(agente, ambiente)


def imprimir_politica(agente: Agente, ambiente: AmbienteCliffWalking) -> None:
    print("\n=== POLITICA APRENDIDA ===")
    for linha in range(ambiente.N_LINHAS):
        simbolos = []
        for coluna in range(ambiente.N_COLUNAS):
            estado = linha * ambiente.N_COLUNAS + coluna
            if estado == ambiente.INICIO:
                simbolos.append("S")
            elif estado in ambiente.PRECIPICIO:
                simbolos.append("C")
            elif estado == ambiente.OBJETIVO:
                simbolos.append("G")
            else:
                acao = agente.seleccao_accao.accao_sofrega(estado)
                simbolos.append(SIMBOLOS[acao])
        print(" ".join(simbolos))


if __name__ == "__main__":
    executar_teste_cliff_walking()
