import argparse
import random

import sys
from pathlib import Path

# Implementação da procura local na pasta auto_learning/procura
AL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AL / "procura"))

from estado import Estado
from hill_climbing import HillClimbing
from problema import Problema
from simulated_annealing import SimulatedAnnealing, escalonamento_exponencial


class EstadoRainhas(Estado[tuple[int, ...]]):
    @property
    def posicoes(self) -> tuple[int, ...]:
        return self.valor


class ProblemaRainhas(Problema):
    def __init__(
        self, tamanho: int = 8, estado_inicial: tuple[int, ...] | None = None
    ):
        if tamanho < 1:
            raise ValueError("tamanho deve ser pelo menos 1")
        self.tamanho = tamanho
        inicial = EstadoRainhas(
            estado_inicial
            if estado_inicial is not None
            else tuple(0 for _ in range(tamanho))
        )
        self._validar_estado(inicial)
        super().__init__(inicial)

    def sucessores(self, estado: EstadoRainhas) -> list[EstadoRainhas]:
        self._validar_estado(estado)
        sucessores = []
        for coluna in range(self.tamanho):
            for linha in range(self.tamanho):
                if linha != estado.posicoes[coluna]:
                    posicoes = list(estado.posicoes)
                    posicoes[coluna] = linha
                    sucessores.append(EstadoRainhas(tuple(posicoes)))
        return sucessores

    def avaliar(self, estado: EstadoRainhas) -> float:
        self._validar_estado(estado)
        conflitos = 0
        for coluna_a in range(self.tamanho):
            for coluna_b in range(coluna_a + 1, self.tamanho):
                linha_a = estado.posicoes[coluna_a]
                linha_b = estado.posicoes[coluna_b]
                if linha_a == linha_b or abs(linha_a - linha_b) == coluna_b - coluna_a:
                    conflitos += 1
        return -float(conflitos)

    def estado_inicial_aleatorio(self) -> EstadoRainhas:
        return EstadoRainhas(
            tuple(random.randrange(self.tamanho) for _ in range(self.tamanho))
        )

    def solucao(self, estado: EstadoRainhas) -> bool:
        return self.avaliar(estado) == 0

    def formatar_tabuleiro(self, estado: EstadoRainhas) -> str:
        self._validar_estado(estado)
        return "\n".join(
            " ".join("Q" if estado.posicoes[coluna] == linha else "." for coluna in range(self.tamanho))
            for linha in range(self.tamanho)
        )

    def _validar_estado(self, estado: EstadoRainhas) -> None:
        if len(estado.posicoes) != self.tamanho:
            raise ValueError("o estado deve conter uma posição por coluna")
        if any(linha < 0 or linha >= self.tamanho for linha in estado.posicoes):
            raise ValueError("cada posição deve estar entre 0 e tamanho - 1")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hill-Climbing para o problema das rainhas")
    parser.add_argument("-n", "--tamanho", type=int, default=8)
    parser.add_argument("-r", "--reinicios", type=int, default=100)
    parser.add_argument(
        "--algoritmo",
        choices=("original", "estocastico", "sucessor-unico", "reinicio-aleatorio", "simulated-annealing"),
        default="reinicio-aleatorio",
    )
    parser.add_argument("--tmax", type=int, default=5000)
    parser.add_argument("--temperatura", type=float, default=1.0)
    parser.add_argument("-k", type=float, default=0.999)
    args = parser.parse_args()

    problema = ProblemaRainhas(args.tamanho)
    algoritmo = HillClimbing()
    if args.algoritmo == "original":
        resultado = algoritmo.hill_climbing(problema)
    elif args.algoritmo == "estocastico":
        resultado = algoritmo.hill_climbing_stochastic(problema)
    elif args.algoritmo == "sucessor-unico":
        resultado = algoritmo.hill_climbing_stochastic_single_successor(problema)
    elif args.algoritmo == "simulated-annealing":
        f_t = escalonamento_exponencial(args.temperatura, args.k)
        resultado = SimulatedAnnealing().simulated_annealing(problema, f_t, args.tmax)
    else:
        resultado = algoritmo.random_restart_hill_climbing(problema, args.reinicios)

    if resultado is None:
        print("Nenhum estado explorado (reinicios igual a zero).")
        return

    if problema.solucao(resultado):
        print("Solucao encontrada.")
    else:
        print("Nao foi encontrada uma solucao; melhor estado alcancado:")
    print(problema.formatar_tabuleiro(resultado))
    print(f"Conflitos: {-int(problema.avaliar(resultado))}")


if __name__ == "__main__":
    main()
