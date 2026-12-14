import unittest

import sys
from pathlib import Path

# Implementação da aprendizagem por reforço na pasta reinf_learning/aprendizagem
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aprendizagem"))

from cliff_walking import caminho_sofrego, treinar
from cliff_walking_ambiente import AmbienteCliffWalking
from memoria_aprendizagem import MemoriaDeAprendizagem
from q_learning import QLearning
from sarsa import SARSA
from selecao_acao import SeleccaoAccaoEGreedy


class AmbienteCliffWalkingTests(unittest.TestCase):
    def test_falling_into_the_cliff_returns_to_start(self):
        ambiente = AmbienteCliffWalking()
        ambiente.reiniciar()

        self.assertEqual(ambiente.passo(1), (ambiente.INICIO, -100.0, False))
        self.assertEqual(ambiente.quedas_no_precipicio, 1)

    def test_reaching_the_goal_ends_the_episode(self):
        ambiente = AmbienteCliffWalking()
        ambiente.estado_atual = 35

        self.assertEqual(ambiente.passo(2), (ambiente.OBJETIVO, -1.0, True))
        self.assertEqual(ambiente.accoes(ambiente.OBJETIVO), [])

    def test_moves_against_the_border_keep_the_position(self):
        ambiente = AmbienteCliffWalking()
        ambiente.reiniciar()

        self.assertEqual(ambiente.passo(3), (ambiente.INICIO, -1.0, False))
        self.assertEqual(ambiente.passo(2), (ambiente.INICIO, -1.0, False))


class AprendizagemCliffWalkingTests(unittest.TestCase):
    def test_greedy_path_follows_q(self):
        memoria = MemoriaDeAprendizagem()
        for estado in range(48):
            memoria.actualizar(estado, 1, 1.0)
        memoria.actualizar(36, 0, 2.0)
        memoria.actualizar(35, 2, 2.0)

        self.assertEqual(caminho_sofrego(memoria), [36] + list(range(24, 36)) + [47])

    def test_training_records_reward_and_steps_per_episode(self):
        _, ambiente, recompensas, passos = treinar(QLearning, 20)

        self.assertEqual((len(recompensas), len(passos)), (20, 20))
        self.assertEqual(sum(recompensas), -sum(passos) - 99 * ambiente.quedas_no_precipicio)

    def test_final_state_update_uses_only_the_reward(self):
        for classe in (SARSA, QLearning):
            memoria = MemoriaDeAprendizagem()
            memoria.actualizar(47, 0, 100.0)
            algoritmo = classe(memoria, SeleccaoAccaoEGreedy([0, 1, 2, 3], memoria), alfa=1.0, gama=1.0)

            algoritmo.aprender(35, 2, -1.0, 47, None, True)

            self.assertEqual(memoria.q(35, 2), -1.0, classe.__name__)

    def test_q_learning_learns_the_shortest_path_next_to_the_cliff(self):
        caminho = caminho_sofrego(treinar(QLearning)[0].memoria)

        self.assertEqual(caminho, [36] + list(range(24, 36)) + [47])

    def test_sarsa_learns_a_safer_path(self):
        caminho = caminho_sofrego(treinar(SARSA)[0].memoria)

        self.assertEqual(caminho[-1], AmbienteCliffWalking.OBJETIVO)
        self.assertGreater(len(caminho) - 1, 13)


if __name__ == "__main__":
    unittest.main()
