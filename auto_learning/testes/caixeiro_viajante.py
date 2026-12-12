import argparse
import math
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


class EstadoCaixeiroViajante(Estado[tuple[int, ...]]):
    @property
    def percurso(self) -> tuple[int, ...]:
        return self.valor


class ProblemaCaixeiroViajante(Problema):
    def __init__(
        self,
        cidades: list[tuple[float, float]],
        estado_inicial: tuple[int, ...] | None = None,
        distancia_objetivo: float | None = None,
    ):
        if len(cidades) < 3:
            raise ValueError("devem existir pelo menos 3 cidades")
        self.cidades = cidades
        self.distancia_objetivo = distancia_objetivo
        self.distancias = [[math.dist(a, b) for b in cidades] for a in cidades]
        inicial = EstadoCaixeiroViajante(
            estado_inicial
            if estado_inicial is not None
            else tuple(range(len(cidades)))
        )
        self._validar_estado(inicial)
        super().__init__(inicial)

    def sucessores(self, estado: EstadoCaixeiroViajante) -> list[EstadoCaixeiroViajante]:
        # inverte o troço entre i e j (a cidade 0 não muda)
        self._validar_estado(estado)
        percurso = estado.percurso
        sucessores = []
        for i in range(1, len(percurso) - 1):
            for j in range(i + 1, len(percurso)):
                novo = percurso[:i] + percurso[i:j + 1][::-1] + percurso[j + 1:]
                sucessores.append(EstadoCaixeiroViajante(novo))
        return sucessores

    def distancia(self, estado: EstadoCaixeiroViajante) -> float:
        percurso = estado.percurso
        return sum(
            self.distancias[percurso[i]][percurso[(i + 1) % len(percurso)]]
            for i in range(len(percurso))
        )

    def avaliar(self, estado: EstadoCaixeiroViajante) -> float:
        self._validar_estado(estado)
        return -self.distancia(estado)

    def estado_inicial_aleatorio(self) -> EstadoCaixeiroViajante:
        resto = list(range(1, len(self.cidades)))
        random.shuffle(resto)
        return EstadoCaixeiroViajante((0, *resto))

    def solucao(self, estado: EstadoCaixeiroViajante) -> bool:
        if self.distancia_objetivo is None:
            return False
        return self.distancia(estado) <= self.distancia_objetivo

    def formatar_percurso(self, estado: EstadoCaixeiroViajante) -> str:
        self._validar_estado(estado)
        return " -> ".join(str(cidade) for cidade in (*estado.percurso, estado.percurso[0]))

    def _validar_estado(self, estado: EstadoCaixeiroViajante) -> None:
        if sorted(estado.percurso) != list(range(len(self.cidades))):
            raise ValueError("o percurso deve visitar cada cidade uma vez")
        if estado.percurso[0] != 0:
            raise ValueError("o percurso deve começar na cidade 0")


def cidades_aleatorias(numero: int, semente: int | None = None) -> list[tuple[float, float]]:
    gerador = random.Random(semente)
    return [(gerador.uniform(0, 100), gerador.uniform(0, 100)) for _ in range(numero)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Procura local para o problema do caixeiro viajante")
    parser.add_argument("-n", "--cidades", type=int, default=10)
    parser.add_argument("-s", "--semente", type=int, default=1)
    parser.add_argument("-r", "--reinicios", type=int, default=100)
    parser.add_argument(
        "--algoritmo",
        choices=("original", "estocastico", "sucessor-unico", "reinicio-aleatorio", "simulated-annealing"),
        default="simulated-annealing",
    )
    parser.add_argument("--tmax", type=int, default=1000)
    parser.add_argument("--temperatura", type=float, default=100.0)
    parser.add_argument("-k", type=float, default=0.99)
    args = parser.parse_args()

    problema = ProblemaCaixeiroViajante(cidades_aleatorias(args.cidades, args.semente))
    print(f"Percurso inicial: {problema.formatar_percurso(problema.estado_inicial)}")
    print(f"Distancia inicial: {problema.distancia(problema.estado_inicial):.2f}")

    if args.algoritmo == "simulated-annealing":
        f_t = escalonamento_exponencial(args.temperatura, args.k)
        resultado = SimulatedAnnealing().simulated_annealing(problema, f_t, args.tmax)
    else:
        algoritmo = HillClimbing()
        if args.algoritmo == "original":
            resultado = algoritmo.hill_climbing(problema)
        elif args.algoritmo == "estocastico":
            resultado = algoritmo.hill_climbing_stochastic(problema)
        elif args.algoritmo == "sucessor-unico":
            resultado = algoritmo.hill_climbing_stochastic_single_successor(problema)
        else:
            resultado = algoritmo.random_restart_hill_climbing(problema, args.reinicios)

    if resultado is None:
        print("Nenhum estado explorado (reinicios igual a zero).")
        return

    print(f"Percurso final: {problema.formatar_percurso(resultado)}")
    print(f"Distancia final: {problema.distancia(resultado):.2f}")


if __name__ == "__main__":
    main()
