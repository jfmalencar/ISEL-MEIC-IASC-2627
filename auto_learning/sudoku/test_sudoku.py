import random
import unittest

import sys
from pathlib import Path

# Implementação da procura local na pasta auto_learning/procura
AL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AL / "procura"))

from hill_climbing import HillClimbing
from simulated_annealing import SimulatedAnnealing, escalonamento_exponencial
from sudoku import BLOCOS, PUZZLES, EstadoSudoku, ProblemaSudoku, formatar_grelha

SOLUCAO_FACIL = tuple(
    int(valor)
    for valor in "534678912672195348198342567859761423426853791713924856961537284287419635345286179"
)


def trocar(grelha, a, b):
    grelha = list(grelha)
    grelha[a], grelha[b] = grelha[b], grelha[a]
    return tuple(grelha)


class ProblemaSudokuTests(unittest.TestCase):
    def setUp(self):
        self.problema = ProblemaSudoku(PUZZLES["facil"])

    def test_solved_grid_has_no_conflicts(self):
        estado = EstadoSudoku(SOLUCAO_FACIL)

        self.assertEqual(self.problema.avaliar(estado), 0.0)
        self.assertTrue(self.problema.solucao(estado))

    def test_swap_counts_row_and_column_conflicts(self):
        linhas_e_colunas_diferentes = EstadoSudoku(trocar(SOLUCAO_FACIL, 2, 10))
        mesma_linha = EstadoSudoku(trocar(SOLUCAO_FACIL, 10, 11))

        self.assertEqual(self.problema.avaliar(linhas_e_colunas_diferentes), -4.0)
        self.assertEqual(self.problema.avaliar(mesma_linha), -2.0)
        self.assertFalse(self.problema.solucao(mesma_linha))

    def test_initial_state_fills_blocks_and_keeps_clues(self):
        for estado in (self.problema.estado_inicial, self.problema.estado_inicial_aleatorio()):
            for pista, valor in zip(self.problema.pistas, estado.grelha):
                if pista:
                    self.assertEqual(pista, valor)
            for bloco in BLOCOS:
                self.assertEqual(sorted(estado.grelha[casa] for casa in bloco), list(range(1, 10)))

    def test_successors_swap_two_free_cells_of_the_same_block(self):
        estado = self.problema.estado_inicial

        sucessores = self.problema.sucessores(estado)

        esperado = sum(len(livres) * (len(livres) - 1) // 2 for livres in self.problema.livres)
        self.assertEqual(len(sucessores), esperado)
        self.assertEqual(len({sucessor.grelha for sucessor in sucessores}), esperado)
        for sucessor in sucessores:
            diferentes = [i for i in range(81) if sucessor.grelha[i] != estado.grelha[i]]
            self.assertEqual(len(diferentes), 2)
            self.assertTrue(any(set(diferentes) <= set(bloco) for bloco in BLOCOS))
            self.assertTrue(all(self.problema.pistas[i] == 0 for i in diferentes))

    def test_rejects_invalid_puzzles_and_states(self):
        with self.assertRaises(ValueError):
            ProblemaSudoku("123")
        with self.assertRaises(ValueError):
            ProblemaSudoku("5" * 2 + "0" * 79)
        with self.assertRaises(ValueError):
            ProblemaSudoku(PUZZLES["facil"], trocar(SOLUCAO_FACIL, 0, 2))

    def test_formats_grid(self):
        linhas = formatar_grelha(self.problema.pistas).split("\n")

        self.assertEqual(linhas[0], "5 3 . | . 7 . | . . .")
        self.assertEqual(linhas[3], "------+-------+------")
        self.assertEqual(len(linhas), 11)

    def test_all_puzzles_are_valid(self):
        for puzzle in PUZZLES.values():
            ProblemaSudoku(puzzle)

    def test_hill_climbing_improves_initial_state(self):
        resultado = HillClimbing().hill_climbing(self.problema)

        self.assertGreater(self.problema.avaliar(resultado), self.problema.avaliar(self.problema.estado_inicial))

    def test_simulated_annealing_solves_easy_puzzle(self):
        random.seed(0)

        resultado = SimulatedAnnealing().simulated_annealing(
            self.problema, escalonamento_exponencial(1.0, 0.9995), 15000
        )

        self.assertTrue(self.problema.solucao(resultado))
        self.assertEqual(resultado.grelha, SOLUCAO_FACIL)


if __name__ == "__main__":
    unittest.main()
