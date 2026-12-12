import unittest
from unittest.mock import patch

from estado import Estado
from problema import Problema
from simulated_annealing import SimulatedAnnealing, escalonamento_exponencial


class ProblemaDeTeste(Problema):
    def __init__(self, inicial, transicoes, solucoes=()):
        super().__init__(inicial)
        self.transicoes = transicoes
        self.solucoes = solucoes

    def sucessores(self, estado):
        return self.transicoes.get(estado.valor, [])

    def avaliar(self, estado):
        return estado.valor

    def estado_inicial_aleatorio(self):
        return self.estado_inicial

    def solucao(self, estado):
        return estado.valor in self.solucoes


class SimulatedAnnealingTests(unittest.TestCase):
    def setUp(self):
        self.algoritmo = SimulatedAnnealing()

    def test_accepts_better_successor(self):
        problema = ProblemaDeTeste(Estado(1), {1: [Estado(2)], 2: [Estado(2)]})

        resultado = self.algoritmo.simulated_annealing(problema, lambda t: 1.0, 5)

        self.assertEqual(resultado.valor, 2)

    def test_rejects_worse_successor_at_zero_temperature(self):
        problema = ProblemaDeTeste(Estado(5), {5: [Estado(4)]})

        resultado = self.algoritmo.simulated_annealing(problema, lambda t: 0.0, 10)

        self.assertEqual(resultado.valor, 5)

    def test_accepts_worse_successor_with_probability(self):
        problema = ProblemaDeTeste(Estado(5), {5: [Estado(4)]})

        with patch("simulated_annealing.random.random", return_value=0.0):
            resultado = self.algoritmo.simulated_annealing(problema, lambda t: 1.0, 0)

        self.assertEqual(resultado.valor, 4)

    def test_rejects_worse_successor_when_random_is_above_probability(self):
        problema = ProblemaDeTeste(Estado(5), {5: [Estado(4)]})

        # e^(-1/1) = 0.37 < 0.9
        with patch("simulated_annealing.random.random", return_value=0.9):
            resultado = self.algoritmo.simulated_annealing(problema, lambda t: 1.0, 0)

        self.assertEqual(resultado.valor, 5)

    def test_stops_when_solution_is_found(self):
        problema = ProblemaDeTeste(Estado(1), {1: [Estado(3)], 3: [Estado(1)]}, solucoes={3})
        temperaturas = []

        def f_t(t):
            temperaturas.append(t)
            return 1.0

        resultado = self.algoritmo.simulated_annealing(problema, f_t, 100)

        self.assertEqual(resultado.valor, 3)
        self.assertEqual(temperaturas, [0])

    def test_runs_from_t_zero_to_t_max(self):
        problema = ProblemaDeTeste(Estado(1), {1: [Estado(1)]})
        temperaturas = []

        def f_t(t):
            temperaturas.append(t)
            return 1.0

        self.algoritmo.simulated_annealing(problema, f_t, 4)

        self.assertEqual(temperaturas, [0, 1, 2, 3, 4])

    def test_returns_state_when_there_are_no_successors(self):
        problema = ProblemaDeTeste(Estado(1), {})

        resultado = self.algoritmo.simulated_annealing(problema, lambda t: 1.0, 10)

        self.assertEqual(resultado.valor, 1)

    def test_exponential_schedule(self):
        f_t = escalonamento_exponencial(100, 0.99)

        self.assertEqual(f_t(0), 100)
        self.assertAlmostEqual(f_t(1), 99)
        self.assertAlmostEqual(f_t(2), 98.01)


if __name__ == "__main__":
    unittest.main()
