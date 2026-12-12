from abc import ABC, abstractmethod
from estado import Estado

class Problema(ABC):
    def __init__(self, estado_inicial: Estado):
        self._estado_inicial = estado_inicial

    @property
    def estado_inicial(self) -> Estado:
        return self._estado_inicial

    @abstractmethod
    def sucessores(self, estado: Estado) -> list[Estado]:
        pass

    @abstractmethod
    def avaliar(self, estado: Estado) -> float:
        pass

    @abstractmethod
    def estado_inicial_aleatorio(self) -> Estado:
        pass

    @abstractmethod
    def solucao(self, estado: Estado) -> bool:
        pass