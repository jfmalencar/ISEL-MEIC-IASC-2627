import unittest
from unittest.mock import patch

import sys
from pathlib import Path

# Implementação da procura local na pasta auto_learning/procura
AL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AL / "procura"))

from hill_climbing import HillClimbing
from rainhas import EstadoRainhas, ProblemaRainhas


class ProblemaRainhasTests(unittest.TestCase):
    def test_evaluation_counts_row_and_diagonal_conflicts(self):
        problema = ProblemaRainhas(4)

        self.assertEqual(problema.avaliar(EstadoRainhas((0, 0, 0, 0))), -6.0)
        self.assertEqual(problema.avaliar(EstadoRainhas((0, 1, 2, 3))), -6.0)
        self.assertEqual(problema.avaliar(EstadoRainhas((1, 3, 0, 2))), 0.0)

    def test_successors_move_one_queen_within_its_column(self):
        problema = ProblemaRainhas(4, (0, 1, 2, 3))

        sucessores = problema.sucessores(problema.estado_inicial)

        self.assertEqual(len(sucessores), 12)
        self.assertTrue(
            all(
                sum(a != b for a, b in zip(problema.estado_inicial.posicoes, sucessor.posicoes))
                == 1
                for sucessor in sucessores
            )
        )

    def test_random_restart_preserves_a_solution_as_its_initial_state(self):
        problema = ProblemaRainhas(4)
        solucao = EstadoRainhas((1, 3, 0, 2))

        with patch.object(problema, "estado_inicial_aleatorio", return_value=solucao):
            resultado = HillClimbing().random_restart_hill_climbing(problema, 1)

        self.assertEqual(resultado.posicoes, solucao.posicoes)
        self.assertTrue(problema.solucao(resultado))

    def test_rejects_invalid_board_size_and_positions(self):
        with self.assertRaises(ValueError):
            ProblemaRainhas(0)
        with self.assertRaises(ValueError):
            ProblemaRainhas(4, (0, 1, 4, 3))

    def test_formats_board(self):
        problema = ProblemaRainhas(4, (1, 3, 0, 2))

        tabuleiro = problema.formatar_tabuleiro(problema.estado_inicial)

        self.assertEqual(
            tabuleiro,
            ". . Q .\n"
            "Q . . .\n"
            ". . . Q\n"
            ". Q . .",
        )


if __name__ == "__main__":
    unittest.main()
