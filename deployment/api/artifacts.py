import os
import pickle
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.gaussian_process import GaussianProcessRegressor
from src.models.gp.hybrid import HybridModel, get_gp_kernel
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.svm import SVR

from src.features.feature import get_production_dataset
from src.models.lstm.lstm import LSTMModel
from deployment.api.predictors import ensure_latest_data


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def env(key: str, default: str) -> str:
    return os.getenv(key, default)


MODEL_DIR = Path(env("MODEL_DIR", "models")).resolve()
DATA_DIR = Path(env("DATA_DIR", "data")).resolve()


@dataclass(frozen=True)
class ArtifactStatus:
    gp: bool
    hybrid: bool
    lstm: bool


# Filelock for training artifacts, to avoid race conditions when multiple requests arrive simultaneously
class FileLock:
    def __init__(self, path: Path, timeout_s: int = 600, poll_s: float = 0.2) -> None:
        self.path = path
        self.timeout_s = timeout_s
        self.poll_s = poll_s

    def __enter__(self) -> "FileLock":
        start = time.time()
        while True:
            try:
                # atomic create
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode("utf-8"))
                os.close(fd)
                return self
            except FileExistsError:
                if time.time() - start > self.timeout_s:
                    raise TimeoutError(f"Timed out waiting for lock: {self.path}")
                time.sleep(self.poll_s)

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self.path.unlink(missing_ok=True)
        except Exception:
            pass


def artifacts_status(model_dir: Path = MODEL_DIR) -> ArtifactStatus:
    return ArtifactStatus(
        gp=(model_dir / "gp.pkl").exists(),
        hybrid=(model_dir / "hybrid_gp.pkl").exists()
        and (model_dir / "hybrid_svm.pkl").exists(),
        lstm=(model_dir / "lstm.pt").exists(),
    )


def ensure_dirs() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)


def assert_data_present() -> None:
    if not DATA_DIR.exists():
        raise RuntimeError(f"DATA_DIR not found: {DATA_DIR}")
    has_files = any(DATA_DIR.rglob("*"))
    if not has_files:
        raise RuntimeError(f"No data files found in DATA_DIR: {DATA_DIR}")


# training
def load_daily_xy(days: int = 365) -> tuple[np.ndarray, np.ndarray]:
    # uses get_standard_dataset(daily=True) and expects ds.tensor (X) and ds.target (Y, 24 horizons)
    end = utc_now().date() - timedelta(days=2)
    start = end - timedelta(days=days + 1)

    ensure_latest_data()

    start_dt = datetime(start.year, start.month, start.day)
    end_dt = datetime(end.year, end.month, end.day)

    ds = get_production_dataset(start_dt, end_dt, daily=True)

    if len(ds) == 0:
        raise RuntimeError("Daily dataset empty. Check DATA_DIR mount and file paths.")

    x = ds.dataframe.to_numpy()
    if not hasattr(ds, "target_dataframe"):
        raise AttributeError(
            "Dataset has no .target_dataframe. Adapt _load_daily_xy() to your dataset API."
        )
    y = ds.target_dataframe.to_numpy()

    if y.ndim == 1:
        y = y.reshape(-1, 1)

    if y.shape[1] != 24:
        raise RuntimeError(
            f"Expected 24-hour target for daily models, got shape={y.shape}"
        )
    print(f"Loaded daily dataset: X={x.shape}, Y={y.shape}")
    return x, y


def train_gp(x: np.ndarray, y: np.ndarray) -> GaussianProcessRegressor:
    kernel = get_gp_kernel()

    gpr = GaussianProcessRegressor(
        kernel=kernel, normalize_y=True, n_restarts_optimizer=1
    )
    gpr = gpr.fit(x, y)

    return gpr


def train_svm(x: np.ndarray, y: np.ndarray) -> MultiOutputRegressor:
    base = SVR(C=10.0, epsilon=0.1, gamma="scale")
    reg = MultiOutputRegressor(base)
    reg = reg.fit(x, y)
    return reg


def train_and_save_daily_models(model_dir: Path = MODEL_DIR) -> None:
    assert_data_present()
    ensure_dirs()

    x, y = load_daily_xy(days=365)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

    gp = train_gp(x_train, y_train)
    (model_dir / "gp.pkl").write_bytes(pickle.dumps(gp))

    hybrid_gp = gp
    hybrid_svm = train_svm(x_train, y_train)
    (model_dir / "hybrid_gp.pkl").write_bytes(pickle.dumps(hybrid_gp))
    (model_dir / "hybrid_svm.pkl").write_bytes(pickle.dumps(hybrid_svm))


def train_and_save_lstm(model_dir: Path = MODEL_DIR) -> None:
    raise RuntimeError("Auto-training LSTM is not implemented here. ")


# entrypoint
def ensure_artifacts(model_dir: Path = MODEL_DIR) -> ArtifactStatus:
    ensure_dirs()
    status = artifacts_status(model_dir)
    if status.gp and status.hybrid and status.lstm:
        return status

    lock = model_dir / ".train.lock"
    with FileLock(lock):
        # re-check after acquiring lock
        status = artifacts_status(model_dir)
        if not status.gp or not status.hybrid:
            train_and_save_daily_models(model_dir)
        status = artifacts_status(model_dir)
        return status
