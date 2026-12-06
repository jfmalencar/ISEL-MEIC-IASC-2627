import math
import random
from typing import Callable

from problema import Problema
from estado import Estado


def escalonamento_exponencial(temperatura_inicial: float, k: float) -> Callable[[int], float]:
    # T(t) = T(0) * k^t
    return lambda t: temperatura_inicial * k ** t


class SimulatedAnnealing:

    def simulated_annealing(
        self, problema: Problema, f_t: Callable[[int], float], t_max: int
    ) -> Estado:
        estado = problema.estado_inicial
        valor_estado = problema.avaliar(estado)
        for t in range(t_max + 1):
            temperatura = f_t(t)
            sucessores = problema.sucessores(estado)
            if not sucessores:
                break
            sucessor = random.choice(sucessores)
            if problema.solucao(sucessor):
                estado = sucessor
                break
            valor_sucessor = problema.avaliar(sucessor)
            delta_e = valor_sucessor - valor_estado
            if delta_e > 0 or (temperatura > 0 and random.random() < math.exp(delta_e / temperatura)):
                estado = sucessor
                valor_estado = valor_sucessor
        return estado
