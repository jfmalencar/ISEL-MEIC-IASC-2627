import random

class MemoriaExperiencia:
    """Memória de experiência (RA-5 p. 2-5): guarda as últimas dim_max experiências
    (s, a, r, s', final) e devolve amostras aleatórias sem repetição."""

    def __init__(self, dim_max: int):
        if dim_max <= 0:
            raise ValueError("dim_max deve ser maior que zero")
        self.dim_max = dim_max
        self.memoria = []

    def actualizar(self, experiencia):
        if len(self.memoria) == self.dim_max:
            self.memoria.pop(0)
        self.memoria.append(experiencia)

    def amostrar(self, max_amostras: int):
        num_amostras = min(max_amostras, len(self.memoria))
        return random.sample(self.memoria, num_amostras)
