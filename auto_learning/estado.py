from typing import Generic, TypeVar


ValorEstado = TypeVar("ValorEstado")


class Estado(Generic[ValorEstado]):
    def __init__(self, valor: ValorEstado):
        self.valor = valor