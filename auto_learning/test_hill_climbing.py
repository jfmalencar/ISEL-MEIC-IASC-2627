import unittest
from unittest.mock import patch

from estado import Estado
from hill_climbing import HillClimbing
from problema import Problema


class ProblemaDeTeste(Problema):
    def __init__(self, inicial, transicoes, iniciais_aleatorios=(), solucoes=()):
        super().__init__(inicial)
        self.transicoes = transicoes
        self.iniciais_aleatorios = iter(iniciais_aleatorios)
        self.solucoes = solucoes

    def sucessores(self, estado):
        return self.transicoes.get(estado.valor, [])

    def avaliar(self, estado):
        return estado.valor

    def estado_inicial_aleatorio(self):
        return next(self.iniciais_aleatorios)

    def solucao(self, estado):
        return estado.valor in self.solucoes


class HillClimbingTests(unittest.TestCase):
    def setUp(self):
        self.algoritmo = HillClimbing()

    def test_original_reaches_local_maximum(self):
        problema = ProblemaDeTeste(
            Estado(1),
            {1: [Estado(2), Estado(3)], 3: [Estado(2)]},
        )

        resultado = self.algoritmo.hill_climbing(problema)

        self.assertEqual(resultado.valor, 3)

    def test_original_returns_state_when_there_are_no_successors(self):
        problema = ProblemaDeTeste(Estado(1), {})

        resultado = self.algoritmo.hill_climbing(problema)

        self.assertEqual(resultado.valor, 1)

    def test_stochastic_selects_only_improving_successors(self):
        problema = ProblemaDeTeste(
            Estado(5),
            {5: [Estado(4), Estado(6), Estado(7)]},
        )

        with patch(
            "hill_climbing.random.choice", side_effect=lambda values: values[-1]
        ) as escolha:
            resultado = self.algoritmo.hill_climbing_stochastic(problema)

        self.assertEqual(resultado.valor, 7)
        self.assertEqual([estado.valor for estado in escolha.call_args.args[0]], [6, 7])

    def test_stochastic_single_successor_stops_at_local_maximum(self):
        problema = ProblemaDeTeste(
            Estado(5),
            {5: [Estado(4), Estado(6)], 6: [Estado(5)]},
        )

        resultado = self.algoritmo.hill_climbing_stochastic_single_successor(problema)

        self.assertEqual(resultado.valor, 6)

    def test_random_restart_returns_best_state_found(self):
        problema = ProblemaDeTeste(
            Estado(0),
            {1: [Estado(4)], 4: [Estado(2)], 5: [Estado(6)]},
            iniciais_aleatorios=[Estado(1), Estado(5), Estado(3)],
        )

        with patch.object(
            self.algoritmo,
            "hill_climbing",
            side_effect=AssertionError("não deve delegar ao algoritmo original"),
        ):
            resultado = self.algoritmo.random_restart_hill_climbing(problema, 3)

        self.assertEqual(resultado.valor, 6)

    def test_random_restart_returns_first_solution(self):
        problema = ProblemaDeTeste(
            Estado(0),
            {},
            iniciais_aleatorios=[Estado(1), Estado(5)],
            solucoes={1},
        )

        resultado = self.algoritmo.random_restart_hill_climbing(problema, 2)

        self.assertEqual(resultado.valor, 1)

    def test_random_restart_rejects_negative_limit(self):
        problema = ProblemaDeTeste(Estado(0), {})

        with self.assertRaises(ValueError):
            self.algoritmo.random_restart_hill_climbing(problema, -1)

    def test_random_restart_with_zero_limit_returns_none(self):
        problema = ProblemaDeTeste(Estado(0), {})

        resultado = self.algoritmo.random_restart_hill_climbing(problema, 0)

        self.assertIsNone(resultado)


if __name__ == "__main__":
    unittest.main()
