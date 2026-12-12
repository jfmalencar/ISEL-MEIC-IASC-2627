import random
import unittest

import sys
from pathlib import Path

# Procura local (procura) e problemas (testes, sudoku)
AL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AL / "procura"))
sys.path.insert(0, str(AL / "testes"))
sys.path.insert(0, str(AL / "sudoku"))

from caixeiro_viajante import ProblemaCaixeiroViajante, cidades_aleatorias
from experiencias import ProblemaInstrumentado, algoritmos
from rainhas import ProblemaRainhas
from sudoku import PUZZLES, ProblemaSudoku


class ProblemaInstrumentadoTests(unittest.TestCase):
    def test_instrumentation_does_not_change_results(self):
        problemas = [
            lambda: ProblemaRainhas(8, (0, 4, 1, 5, 2, 6, 3, 7)),
            lambda: ProblemaCaixeiroViajante(cidades_aleatorias(8, 0)),
            lambda: ProblemaSudoku(PUZZLES["facil"]),
        ]
        for criar in problemas:
            for nome, algoritmo in algoritmos(reinicios=3, t0=1.0, k=0.99, t_max=200).items():
                random.seed(1)
                sem = algoritmo(criar())
                random.seed(1)
                com = algoritmo(ProblemaInstrumentado(criar()))
                self.assertEqual(sem.valor, com.valor, nome)

    def test_records_costs_and_current_state_per_iteration(self):
        instrumentado = ProblemaInstrumentado(ProblemaRainhas(8))

        algoritmos(reinicios=1, t0=1.0, k=0.99, t_max=10)["original"](instrumentado)

        self.assertGreater(instrumentado.avaliacoes, 0)
        self.assertEqual(instrumentado.sucessores_gerados, 56 * len(instrumentado.valores))
        self.assertEqual(len(instrumentado.estados), len(instrumentado.valores))
        self.assertEqual(instrumentado.valores[0], -28.0)


if __name__ == "__main__":
    unittest.main()
