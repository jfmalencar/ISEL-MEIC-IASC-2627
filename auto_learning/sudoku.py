import argparse
import random

from estado import Estado
from hill_climbing import HillClimbing
from problema import Problema
from simulated_annealing import SimulatedAnnealing, escalonamento_exponencial


# Puzzles com solução única (0 = casa livre), lidos linha a linha.
# O fácil é o exemplo da Wikipédia; o médio e o difícil foram gerados a partir de uma
# grelha resolvida, retirando pistas enquanto a solução continuava única.
PUZZLES = {
    "facil": "530070000600195000098000060800060003400803001700020006060000280000419005000080079",
    "medio": "030670902072095008008000507800061000000000000703920800060037200000419030005006070",
    "dificil": "034000912002090000190040000050700003026003000010004856060000080007400035000000100",
}

# Índices das casas de cada bloco 3x3
BLOCOS = [
    [(linha + i) * 9 + (coluna + j) for i in range(3) for j in range(3)]
    for linha in (0, 3, 6)
    for coluna in (0, 3, 6)
]


def formatar_grelha(grelha: tuple[int, ...]) -> str:
    linhas = []
    for linha in range(9):
        if linha in (3, 6):
            linhas.append("------+-------+------")
        valores = [str(grelha[linha * 9 + coluna] or ".") for coluna in range(9)]
        linhas.append(" | ".join(" ".join(valores[i:i + 3]) for i in (0, 3, 6)))
    return "\n".join(linhas)


class EstadoSudoku(Estado[tuple[int, ...]]):
    @property
    def grelha(self) -> tuple[int, ...]:
        return self.valor


class ProblemaSudoku(Problema):
    def __init__(self, puzzle: str, estado_inicial: tuple[int, ...] | None = None):
        if len(puzzle) != 81 or not puzzle.isdigit():
            raise ValueError("o puzzle deve ter 81 algarismos (0 = casa livre)")
        self.pistas = tuple(int(valor) for valor in puzzle)
        self._validar_pistas()
        # Casas livres de cada bloco: só estas podem mudar
        self.livres = [[casa for casa in bloco if self.pistas[casa] == 0] for bloco in BLOCOS]
        inicial = EstadoSudoku(
            estado_inicial
            if estado_inicial is not None
            else self._preencher_blocos(aleatorio=False)
        )
        self._validar_estado(inicial)
        super().__init__(inicial)

    def sucessores(self, estado: EstadoSudoku) -> list[EstadoSudoku]:
        # Trocar duas casas livres do mesmo bloco: o bloco continua com os números 1 a 9
        self._validar_estado(estado)
        sucessores = []
        for livres in self.livres:
            for a in range(len(livres)):
                for b in range(a + 1, len(livres)):
                    grelha = list(estado.grelha)
                    grelha[livres[a]], grelha[livres[b]] = grelha[livres[b]], grelha[livres[a]]
                    sucessores.append(EstadoSudoku(tuple(grelha)))
        return sucessores

    def avaliar(self, estado: EstadoSudoku) -> float:
        # Os blocos estão sempre corretos; contam-se os números repetidos em linhas e colunas
        self._validar_estado(estado)
        grelha = estado.grelha
        conflitos = 0
        for i in range(9):
            conflitos += 9 - len({grelha[i * 9 + j] for j in range(9)})
            conflitos += 9 - len({grelha[j * 9 + i] for j in range(9)})
        return -float(conflitos)

    def estado_inicial_aleatorio(self) -> EstadoSudoku:
        return EstadoSudoku(self._preencher_blocos(aleatorio=True))

    def solucao(self, estado: EstadoSudoku) -> bool:
        return self.avaliar(estado) == 0

    def formatar_tabuleiro(self, estado: EstadoSudoku) -> str:
        self._validar_estado(estado)
        return formatar_grelha(estado.grelha)

    def _preencher_blocos(self, aleatorio: bool) -> tuple[int, ...]:
        grelha = list(self.pistas)
        for bloco, livres in zip(BLOCOS, self.livres):
            em_falta = [valor for valor in range(1, 10) if valor not in {self.pistas[casa] for casa in bloco}]
            if aleatorio:
                random.shuffle(em_falta)
            for casa, valor in zip(livres, em_falta):
                grelha[casa] = valor
        return tuple(grelha)

    def _validar_pistas(self) -> None:
        grupos = [[linha * 9 + coluna for coluna in range(9)] for linha in range(9)]
        grupos += [[linha * 9 + coluna for linha in range(9)] for coluna in range(9)]
        grupos += BLOCOS
        for grupo in grupos:
            valores = [self.pistas[casa] for casa in grupo if self.pistas[casa] != 0]
            if len(valores) != len(set(valores)):
                raise ValueError("as pistas repetem um número numa linha, coluna ou bloco")

    def _validar_estado(self, estado: EstadoSudoku) -> None:
        if len(estado.grelha) != 81:
            raise ValueError("o estado deve conter 81 casas")
        if any(pista != 0 and pista != valor for pista, valor in zip(self.pistas, estado.grelha)):
            raise ValueError("o estado não pode alterar as pistas")
        if any(sorted(estado.grelha[casa] for casa in bloco) != list(range(1, 10)) for bloco in BLOCOS):
            raise ValueError("cada bloco deve conter os números de 1 a 9")


def main() -> None:
    parser = argparse.ArgumentParser(description="Procura local para o Sudoku")
    parser.add_argument("--puzzle", choices=tuple(PUZZLES), default="facil")
    parser.add_argument("-r", "--reinicios", type=int, default=50)
    parser.add_argument(
        "--algoritmo",
        choices=("original", "estocastico", "sucessor-unico", "reinicio-aleatorio", "simulated-annealing"),
        default="simulated-annealing",
    )
    parser.add_argument("--tmax", type=int, default=15000)
    parser.add_argument("--temperatura", type=float, default=1.0)
    parser.add_argument("-k", type=float, default=0.9995)
    args = parser.parse_args()

    problema = ProblemaSudoku(PUZZLES[args.puzzle])
    print("Puzzle:")
    print(formatar_grelha(problema.pistas))
    print(f"Conflitos iniciais: {-int(problema.avaliar(problema.estado_inicial))}")

    algoritmo = HillClimbing()
    if args.algoritmo == "original":
        resultado = algoritmo.hill_climbing(problema)
    elif args.algoritmo == "estocastico":
        resultado = algoritmo.hill_climbing_stochastic(problema)
    elif args.algoritmo == "sucessor-unico":
        resultado = algoritmo.hill_climbing_stochastic_single_successor(problema)
    elif args.algoritmo == "simulated-annealing":
        f_t = escalonamento_exponencial(args.temperatura, args.k)
        resultado = SimulatedAnnealing().simulated_annealing(problema, f_t, args.tmax)
    else:
        resultado = algoritmo.random_restart_hill_climbing(problema, args.reinicios)

    if resultado is None:
        print("Nenhum estado explorado (reinicios igual a zero).")
        return

    if problema.solucao(resultado):
        print("Solucao encontrada.")
    else:
        print("Nao foi encontrada uma solucao; melhor estado alcancado:")
    print(problema.formatar_tabuleiro(resultado))
    print(f"Conflitos: {-int(problema.avaliar(resultado))}")


if __name__ == "__main__":
    main()
