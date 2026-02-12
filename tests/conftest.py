"""Pytest fixtures and helper classes for price forecasting model tests."""

import torch
import pytest
import torch.nn as nn
import pandas as pd
import numpy as np
from src.training.NNtrainer import NNTrainer


class DummyDataset(torch.utils.data.Dataset):
    def __init__(self, size=20, input_dim=5, output_dim=1):
        self.inputs = torch.randn(size, input_dim)
        self.targets = torch.randn(size, output_dim)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]


class SimpleModel(nn.Module):
    def __init__(self, input_dim=5, output_dim=1):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.fc(x)


@pytest.fixture(scope="session", autouse=True)
def deterministic_seed():
    """Set a deterministic seed for tests that rely on randomness."""
    torch.manual_seed(0)


@pytest.fixture
def dummy_dataset():
    return DummyDataset(size=20)


@pytest.fixture
def simple_model():
    return SimpleModel(input_dim=5, output_dim=1)


@pytest.fixture
def train_loader(dummy_dataset):
    # Use num_workers=0 in tests to avoid worker-process overhead
    return torch.utils.data.DataLoader(dummy_dataset, batch_size=4, num_workers=0)


@pytest.fixture
def trainer(simple_model):
    return NNTrainer(model=simple_model)


def make_hourly_df(start_date, hours=24, missing_hours=None):
    """
    Helper to create a DataFrame with hourly timestamps for a single day.
    Optionally remove specified hours.
    """
    times = pd.date_range(start=start_date, periods=hours, freq="h")
    if missing_hours:
        times = times.delete(missing_hours)
    df = pd.DataFrame({"TimeStamp": times, "value": np.arange(len(times))})
    return df
