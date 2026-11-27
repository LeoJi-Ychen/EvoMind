from __future__ import annotations

from abc import ABC, abstractmethod


class InteractionInterface(ABC):
    @abstractmethod
    def start(self) -> int:
        pass

    @abstractmethod
    def stop(self) -> None:
        pass
