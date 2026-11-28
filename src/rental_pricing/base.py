"""The shared interface of every pipeline stage."""

from abc import ABC, abstractmethod


class Stage(ABC):
    """One step of the ML pipeline. Every stage has a run() method."""

    name: str = "stage"

    @abstractmethod
    def run(self):
        """Execute the stage."""

    def log(self, message: str) -> None:
        print(f"[{self.name}] {message}", flush=True)