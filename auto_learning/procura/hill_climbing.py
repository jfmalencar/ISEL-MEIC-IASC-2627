import random
from typing import Optional

from problema import Problema
from estado import Estado


class HillClimbing:

    def hill_climbing(self, problema: Problema, estado_inicial: Optional[Estado] = None) -> Estado:
        estado = estado_inicial or problema.estado_inicial
        valor_estado = float('-inf')
        while True:
            sucessores = problema.sucessores(estado)
            novo_estado = max(sucessores, key=problema.avaliar, default=None)
            if novo_estado is None:
                break
            valor_novo_estado = problema.avaliar(novo_estado)
            if novo_estado is None or valor_novo_estado <= valor_estado:
                break
            else:
                estado = novo_estado
                valor_estado = valor_novo_estado
        return estado

    def hill_climbing_stochastic(self, problema: Problema) -> Estado:
        estado = problema.estado_inicial
        valor_estado = problema.avaliar(estado)
        while True:
            sucessores = [
                sucessor
                for sucessor in problema.sucessores(estado)
                if problema.avaliar(sucessor) > valor_estado
            ]
            if not sucessores:
                return estado
            estado = random.choice(sucessores)
            valor_estado = problema.avaliar(estado)

    def hill_climbing_stochastic_single_successor(
        self, problema: Problema
    ) -> Estado:
        estado = problema.estado_inicial
        valor_estado = float('-inf')
        while True:
            valor_estado = problema.avaliar(estado)
            sucessores = list(problema.sucessores(estado))
            random.shuffle(sucessores)
            for sucessor in sucessores:
                if problema.avaliar(sucessor) > valor_estado:
                    estado = sucessor
                    break
            else:
                return estado
        

    def random_restart_hill_climbing(
        self, problema: Problema, max_reinicios: int
    ) -> Optional[Estado]:
        if max_reinicios < 0:
            raise ValueError("max_reinicios deve ser não negativo")

        melhor_estado = None
        valor_melhor_estado = float('-inf')
        for _ in range(max_reinicios):
            estado = self.hill_climbing(problema, problema.estado_inicial_aleatorio())
            if problema.solucao(estado):
                melhor_estado = estado
                break
            else:
                valor_estado = problema.avaliar(estado)
                if valor_estado > valor_melhor_estado:
                    melhor_estado = estado
                    valor_melhor_estado = valor_estado
        return melhor_estado