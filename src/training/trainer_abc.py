from abc import ABC, abstractmethod
from torch.nn import Module


class TrainerABC(ABC):
    @abstractmethod
    def __init__(self, model: Module):
        pass

    @abstractmethod
    def train_step(self, inputs, targets):
        pass

    @abstractmethod
    def train(self, train_loader, epochs=1, verbose=True):
        pass
