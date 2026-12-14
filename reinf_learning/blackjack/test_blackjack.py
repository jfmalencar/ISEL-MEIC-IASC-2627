import random
import unittest

import sys
from pathlib import Path

# Implementação da aprendizagem por reforço na pasta reinf_learning/aprendizagem
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aprendizagem"))

from agente import Agente
from algoritmos._comum import ConfiguracaoTreino
from algoritmos.q_learning.treino import TreinoQLearning
from ambiente.blackjack_ambiente_52 import AmbienteBlackjack52, EstadoBlackjack
from dyna_q import DynaQ
from qme import QME


def ambiente_com(jogador: list[int], dealer: list[int], baralho: list[int]) -> AmbienteBlackjack52:
    # as cartas saem do fim da lista
    ambiente = AmbienteBlackjack52()
    ambiente._baralho = [(valor, 0) for valor in baralho]
    ambiente.mao_jogador = list(jogador)
    ambiente.mao_dealer = list(dealer)
    soma, as_utilizavel = ambiente._avaliar_mao(jogador)
    ambiente.estado_atual = EstadoBlackjack(soma, dealer[0], as_utilizavel)
    return ambiente


class AmbienteBlackjackTests(unittest.TestCase):
    def test_deals_two_cards_each_from_a_52_card_deck(self):
        ambiente = AmbienteBlackjack52()

        estado = ambiente.reiniciar()

        self.assertEqual(len(ambiente._baralho), 48)
        self.assertEqual(estado.carta_dealer, ambiente.mao_dealer[0])

    def test_usable_ace_counts_as_eleven(self):
        ambiente = AmbienteBlackjack52()

        self.assertEqual(ambiente._avaliar_mao([1, 6]), (17, 1))
        self.assertEqual(ambiente._avaliar_mao([1, 6, 10]), (17, 0))

    def test_hit_over_21_loses(self):
        ambiente = ambiente_com([10, 6], [10, 7], [9])

        estado, recompensa, final = ambiente.passo(1)

        self.assertEqual((estado.soma_jogador, recompensa, final), (25, -1.0, True))

    def test_stick_dealer_draws_until_17(self):
        ambiente = ambiente_com([10, 8], [10, 2], [10, 4])

        estado, recompensa, final = ambiente.passo(0)

        self.assertEqual(ambiente.mao_dealer, [10, 2, 4, 10])
        self.assertEqual((recompensa, final), (1.0, True))
        self.assertEqual(estado, ambiente.estado_atual)

    def test_natural_blackjack_pays_one_and_a_half(self):
        ambiente = ambiente_com([1, 10], [10, 9], [])

        self.assertEqual(ambiente.passo(0)[1], 1.5)


class AprendizagemBlackjackTests(unittest.TestCase):
    def test_simulations_respect_the_final_state(self):
        # no stick o ambiente devolve s' = s; sem o estado final, Q(s, stick) cresceria sem limite
        s = EstadoBlackjack(20, 10, 0)
        for classe, extra in ((DynaQ, {"n_simulacoes": 5}), (QME, {"num_sim": 5, "dim_max": 100})):
            agente = Agente([0, 1])
            algoritmo = classe(agente.memoria, agente.seleccao_accao, alfa=0.5, gama=1.0, **extra)

            for _ in range(50):
                algoritmo.aprender(s, 0, 1.0, s, final=True)

            self.assertAlmostEqual(agente.memoria.q(s, 0), 1.0, msg=classe.__name__)

    def test_trained_agent_beats_random_play(self):
        random.seed(0)
        treino = TreinoQLearning(ConfiguracaoTreino(algoritmo="", num_episodios=20_000, num_avaliacao=2_000))

        resultado = treino.treinar()

        self.assertGreater(resultado.recompensa_avaliacao / 2_000, -0.15)


if __name__ == "__main__":
    unittest.main()
