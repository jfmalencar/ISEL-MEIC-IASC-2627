class AmbienteCliffWalking:
    """Ambiente Cliff Walking numa grelha de 4 linhas por 12 colunas."""

    N_LINHAS = 4
    N_COLUNAS = 12
    INICIO = 36
    OBJETIVO = 47
    PRECIPICIO = frozenset(range(37, 47))
    ACCOES = (0, 1, 2, 3)

    def __init__(self):
        self.estado_atual = self.INICIO
        self.quedas_no_precipicio = 0

    def reiniciar(self) -> int:
        """Reinicia o episódio e devolve a observação inicial."""
        self.estado_atual = self.INICIO
        return self.estado_atual

    def accoes(self, estado: int) -> list[int]:
        """Devolve as quatro ações enquanto o episódio não terminou."""
        if estado == self.OBJETIVO:
            return []
        return list(self.ACCOES)

    def _nova_posicao(self, estado: int, acao: int) -> int:
        linha, coluna = divmod(estado, self.N_COLUNAS)
        if acao == 0:
            linha = max(0, linha - 1)
        elif acao == 1:
            coluna = min(self.N_COLUNAS - 1, coluna + 1)
        elif acao == 2:
            linha = min(self.N_LINHAS - 1, linha + 1)
        else:
            coluna = max(0, coluna - 1)
        return linha * self.N_COLUNAS + coluna

    def passo(self, acao: int) -> tuple[int, float, bool]:
        """Executa uma ação e devolve o novo estado, a recompensa e se terminou."""
        if acao not in self.ACCOES:
            raise ValueError("A ação deve estar no intervalo 0..3.")
        if self.estado_atual == self.OBJETIVO:
            raise RuntimeError("O episódio já terminou.")

        nova_posicao = self._nova_posicao(self.estado_atual, acao)

        if nova_posicao in self.PRECIPICIO:
            self.estado_atual = self.INICIO
            self.quedas_no_precipicio += 1
            return self.estado_atual, -100.0, False

        self.estado_atual = nova_posicao
        terminou = nova_posicao == self.OBJETIVO
        return self.estado_atual, -1.0, terminou
