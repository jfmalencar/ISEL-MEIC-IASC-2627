import unittest

import sys
from pathlib import Path

# Aprendizagem por reforço (aprendizagem) e problemas (testes, blackjack)
RL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL / "aprendizagem"))
sys.path.insert(0, str(RL / "blackjack"))
sys.path.insert(0, str(RL / "testes"))

from experiencias import (BLOCO, TREINOS, caminho_sofrego, junto_ao_precipicio, sem_final,
                          treinar_blackjack, treinar_cliff)
from agente import Agente
from ambiente.blackjack_ambiente_52 import EstadoBlackjack
from memoria_aprendizagem import MemoriaDeAprendizagem
from q_learning import QLearning


class BlackjackTests(unittest.TestCase):
    def test_one_value_per_block_and_same_seed_same_result(self):
        a = treinar_blackjack(TREINOS["Q-Learning"], 1, 3 * BLOCO)
        b = treinar_blackjack(TREINOS["Q-Learning"], 1, 3 * BLOCO)
        self.assertEqual(len(a["blocos"]), 3)
        self.assertEqual(a["blocos"], b["blocos"])

    def test_sem_final_stores_terminal_transitions_as_non_final(self):
        s = EstadoBlackjack(20, 10, 0)
        for nome in ("Dyna-Q", "QME"):
            for classe, esperado in ((TREINOS[nome], True), (sem_final(TREINOS[nome]), False)):
                algoritmo = classe(1).criar_algoritmo(Agente([0, 1]))
                algoritmo.aprender(s, 0, 1.0, s, final=True)
                if nome == "Dyna-Q":
                    self.assertIs(algoritmo.modelo.F[(s, 0)], esperado)
                else:
                    self.assertIs(algoritmo.memoria_experiencia.memoria[0][4], esperado)


class CliffWalkingTests(unittest.TestCase):
    def test_greedy_path_follows_q(self):
        memoria = MemoriaDeAprendizagem()
        for estado in range(48):
            memoria.actualizar(estado, 1, 1.0)
        memoria.actualizar(36, 0, 2.0)
        memoria.actualizar(35, 2, 2.0)
        caminho = caminho_sofrego(memoria)
        self.assertEqual(caminho, [36] + list(range(24, 36)) + [47])
        self.assertTrue(junto_ao_precipicio(caminho))

    def test_q_learning_learns_path_next_to_cliff(self):
        resultado = treinar_cliff(QLearning, 42, 500)
        self.assertTrue(junto_ao_precipicio(resultado["caminho"]))
        self.assertEqual(len(resultado["recompensas"]), 500)


if __name__ == "__main__":
    unittest.main()
