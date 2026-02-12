"""
Unit tests for the NNTrainer class in the training module.
"""

import torch
import pytest
from src.training.NNtrainer import NNTrainer


def test_train_step_valid_loss(trainer):
    """Tests that a single training step returns a valid loss value."""
    inputs = torch.randn(8, 5)
    targets = torch.randn(8, 1)
    loss = trainer.train_step(inputs, targets)
    assert isinstance(loss, float)
    # Loss should be a float and not NaN
    assert not torch.isnan(torch.tensor(loss))


def test_train_runs_without_error(trainer, train_loader):
    """Tests that training runs without errors."""
    trainer.train(train_loader, epochs=2, verbose=False)


def test_evaluate_returns_float(trainer, train_loader):
    """Tests that evaluate method returns a float loss."""
    avg_loss = trainer.evaluate(train_loader)
    assert isinstance(avg_loss, float)
    assert avg_loss >= 0
