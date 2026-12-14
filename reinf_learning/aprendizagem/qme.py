from estado import Estado
from memoria_experiencia import MemoriaExperiencia
from memoria_aprendizagem import MemoriaDeAprendizagem
from q_learning import QLearning
from selecao_acao import SeleccaoAccaoEGreedy


class QME(QLearning):
    """Q-Learning com memória de experiência (RA-5 p. 6): cada experiência real é guardada e
    seguem-se num_sim atualizações com experiências passadas escolhidas ao acaso."""

    def __init__(
        self,
        memoria: MemoriaDeAprendizagem,
        seleccao_accao: SeleccaoAccaoEGreedy,
        alfa: float,
        gama: float,
        num_sim: int,
        dim_max: int,
    ):
        super().__init__(memoria, seleccao_accao, alfa, gama)
        self.num_sim = num_sim
        self.memoria_experiencia = MemoriaExperiencia(dim_max)

    def aprender(
        self,
        s: Estado,
        a,
        r: float,
        s_linha: Estado,
        a_linha=None,
        final: bool = False,
    ):
        super().aprender(s, a, r, s_linha, a_linha, final)
        self.memoria_experiencia.actualizar((s, a, r, s_linha, final))
        self.simular()

    def simular(self):
        amostras = self.memoria_experiencia.amostrar(self.num_sim)
        for s, a, r, s_linha, final in amostras:
            super().aprender(s, a, r, s_linha, final=final)
