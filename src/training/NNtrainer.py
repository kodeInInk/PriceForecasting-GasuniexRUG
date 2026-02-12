import torch
from torch.optim import Adam, SGD, Optimizer
from torch.utils.data import DataLoader
from typing import Callable
import torch.nn as nn
from tqdm import tqdm
from .trainer_abc import TrainerABC
from src.utils.misc import get_device
from pathlib import Path
import logging
from datetime import datetime
import os

LOGGING_DIR = Path(__file__).parent.parent.parent / "logs"


class NNTrainer(TrainerABC):
    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer | None = None,
        criterion: Callable = nn.MSELoss(),
        log: bool = True,
    ):
        self.model = model.to(get_device())
        self.optimizer = (
            optimizer if optimizer is not None else Adam(model.parameters())
        )
        self.criterion = criterion
        self._logging = log
        if self._logging:
            self.log_path = (
                LOGGING_DIR
                / f"{self.model.__class__.__name__}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
            )
            self._init_logging()
        self.device = get_device()

    def _init_logging(self):
        self.logger = logging.getLogger(self.model.__class__.__name__)
        self.logger.setLevel("INFO")
        LOGGING_DIR.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(self.log_path)
        handler.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        handler.setFormatter(formatter)
        self.logger.addHandler(handler)

    def train_step(self, inputs, targets):
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)

        self.optimizer.zero_grad()
        out = self.model(inputs)
        loss = self.criterion(out, targets)
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def train(
        self, train_loader: DataLoader, epochs: int = 1, verbose: bool = False
    ):  # TODO: add option to have validation data during training (log)
        if not self.log_path.exists():
            self._init_logging()

        if verbose:
            print(f"Training model on {len(train_loader)} data points")

        tqdm_iter = tqdm(range(epochs))
        for epoch in tqdm_iter:
            total_loss = 0
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                loss = self.train_step(inputs, targets)
                total_loss += loss
                tqdm_iter.set_postfix({"Loss": loss})
            avg_loss = total_loss / len(train_loader)
            if self._logging:
                self.logger.info(
                    f"Training: Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.4f}"
                )

    def evaluate(self, val_loader: DataLoader, criterion: Callable = None):
        if not self.log_path.exists():
            self._init_logging()

        if criterion is None:
            criterion = self.criterion

        self.model.eval()
        total_loss = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)
                loss = criterion(outputs, targets)
                total_loss += loss.item()
        avg_loss = total_loss / len(val_loader)
        if self._logging:
            self.logger.info(
                f"Evaluation: Average {criterion.__class__.__name__}: {avg_loss:.4f}"
            )
        return avg_loss
