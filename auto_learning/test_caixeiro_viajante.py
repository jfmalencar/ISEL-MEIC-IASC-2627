import math
import random
import unittest

from caixeiro_viajante import EstadoCaixeiroViajante, ProblemaCaixeiroViajante, cidades_aleatorias
from hill_climbing import HillClimbing
from simulated_annealing import SimulatedAnnealing, escalonamento_exponencial

QUADRADO = [(0, 0), (0, 10), (10, 10), (10, 0)]


class ProblemaCaixeiroViajanteTests(unittest.TestCase):
    def test_distance_includes_return_to_origin(self):
        problema = ProblemaCaixeiroViajante(QUADRADO)

        self.assertEqual(problema.distancia(EstadoCaixeiroViajante((0, 1, 2, 3))), 40)
        self.assertAlmostEqual(
            problema.distancia(EstadoCaixeiroViajante((0, 2, 1, 3))), 20 + 2 * math.sqrt(200)
        )
        self.assertEqual(problema.avaliar(EstadoCaixeiroViajante((0, 1, 2, 3))), -40)

    def test_successors_reverse_a_partial_sequence_keeping_the_origin(self):
        problema = ProblemaCaixeiroViajante(cidades_aleatorias(5, 0))

        sucessores = problema.sucessores(problema.estado_inicial)

        self.assertEqual(len(sucessores), 6)
        self.assertEqual(len({sucessor.percurso for sucessor in sucessores}), 6)
        for sucessor in sucessores:
            self.assertEqual(sucessor.percurso[0], 0)
            self.assertEqual(sorted(sucessor.percurso), [0, 1, 2, 3, 4])

    def test_random_initial_state_starts_at_origin(self):
        problema = ProblemaCaixeiroViajante(cidades_aleatorias(8, 0))

        estado = problema.estado_inicial_aleatorio()

        self.assertEqual(estado.percurso[0], 0)
        self.assertEqual(sorted(estado.percurso), list(range(8)))

    def test_solution_only_with_target_distance(self):
        sem_objetivo = ProblemaCaixeiroViajante(QUADRADO)
        com_objetivo = ProblemaCaixeiroViajante(QUADRADO, distancia_objetivo=40)

        self.assertFalse(sem_objetivo.solucao(EstadoCaixeiroViajante((0, 1, 2, 3))))
        self.assertTrue(com_objetivo.solucao(EstadoCaixeiroViajante((0, 1, 2, 3))))
        self.assertFalse(com_objetivo.solucao(EstadoCaixeiroViajante((0, 2, 1, 3))))

    def test_rejects_invalid_routes(self):
        with self.assertRaises(ValueError):
            ProblemaCaixeiroViajante(QUADRADO[:2])
        with self.assertRaises(ValueError):
            ProblemaCaixeiroViajante(QUADRADO, (0, 1, 1, 3))
        with self.assertRaises(ValueError):
            ProblemaCaixeiroViajante(QUADRADO, (1, 0, 2, 3))

    def test_hill_climbing_removes_crossing(self):
        problema = ProblemaCaixeiroViajante(QUADRADO, (0, 2, 1, 3))

        resultado = HillClimbing().hill_climbing(problema)

        self.assertEqual(problema.distancia(resultado), 40)

    def test_simulated_annealing_finds_shortest_route_on_a_circle(self):
        # Cidades num círculo, por ordem baralhada: o percurso mais curto segue o círculo
        random.seed(0)
        angulos = list(range(0, 360, 36))
        random.shuffle(angulos)
        cidades = [(50 + 40 * math.cos(math.radians(a)), 50 + 40 * math.sin(math.radians(a))) for a in angulos]
        problema = ProblemaCaixeiroViajante(cidades)
        otimo = 10 * 2 * 40 * math.sin(math.pi / 10)

        resultado = SimulatedAnnealing().simulated_annealing(
            problema, escalonamento_exponencial(100, 0.99), 1000
        )

        self.assertAlmostEqual(problema.distancia(resultado), otimo, places=6)


if __name__ == "__main__":
    unittest.main()
