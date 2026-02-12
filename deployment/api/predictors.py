import pickle
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal
from datetime import timezone
from zoneinfo import ZoneInfo

import numpy as np
import torch

from src.features.feature import (
    get_low_feature_dataset,
    get_standard_dataset,
    get_production_dataset,
    get_production_only_dataset,
)
from src.data.operations import (
    AddCyclicalTimeFeatures,
    AddTimeColumns,
    AddLagFeatures,
    ShiftFeatures,
    getTop3WeatherFeatures,
)

from src.data.download import download_production_data, download_price_data

from src.models.lstm.lstm import LSTMModel
from src.models.gp.hybrid import HybridModel
import os
from pathlib import Path

# constants

DATA_DIR = Path(os.getenv("DATA_DIR", "data")).resolve()
AMS = ZoneInfo("Europe/Amsterdam")
UTC = timezone.utc

ModelName = Literal["gp", "hybrid", "lstm"]
DailyConfig = Literal["prod"]


@dataclass(frozen=True)
class ForecastResult:
    model: str
    generated_at: str
    timestamps: list[str]
    prices_eur_mwh: list[float]
    meta: dict[str, Any]


# lil helpin methods so that we reduce code duplication on hybrud, gp and lstm


def require_file(path: Path, label: str) -> Path:
    if not path.exists():
        error_msg = f"Missing {label}: {path}\n\n"
        if "models" in str(path):
            error_msg += (
                "Models need to be trained first. Run these notebooks:\n"
                "  - notebooks/gp/hybrid.ipynb (trains hybrid_gp.pkl and hybrid_svm.pkl)\n"
                "  - notebooks/gp/gp.ipynb (trains gp.pkl)\n\n"
                "Then save the .pkl files to: models/\n"
                "OR set up a training pipeline to auto-generate them."
            )
        raise FileNotFoundError(error_msg)
    return path


def get_model_path(model_dir: Path, name: str) -> Path:
    path = model_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Missing model artifact: {path}")
    return path


def forecast_timestamps(from_datetime: datetime, hours: int) -> list[str]:
    base = from_datetime.replace(minute=0, second=0, microsecond=0)
    return [(base + timedelta(hours=h + 1)).isoformat() for h in range(hours)]


def get_header_line_for_last_timestamp(path: Path) -> str:
    # returns the last non-header, non-empty line from a CSV file in order to find the latest timestamp
    lines = path.read_text(encoding="utf-8").splitlines()
    for line in reversed(lines):
        stripped = line.strip()
        if not stripped:
            continue
        lower = stripped.lower()
        if lower.startswith('"validfrom') or lower.startswith('"mtu'):
            continue
        return stripped
    raise RuntimeError(f"No data rows found in: {path}")


def latest_production_time_utc():
    # return latest known production timestamp as UTC datetime
    # production CSV timestamps are interpreted as Europe/Amsterdam local time (CET/CEST)
    solar_dir = DATA_DIR / "NED_DATASET/SOLAR"
    latest_file = max(solar_dir.glob("*.csv"), key=lambda p: p.stem)
    line = get_header_line_for_last_timestamp(latest_file)
    timestamp = line.split(",")[0].strip().strip('"')
    file_date = datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S")
    file_date = file_date.replace(tzinfo=AMS)
    return file_date


def latest_price_time_utc() -> datetime:
    # return latest known price timestamp as UTC datetime
    # price CSV timestamps are interpreted as Europe/Amsterdam local time (CET/CEST
    price_dir = DATA_DIR / "ENTSOE_DATA/DAY_AHEAD_PRICE"
    latest_file = max(price_dir.glob("*.csv"), key=lambda p: p.stem)
    line = get_header_line_for_last_timestamp(latest_file)
    first_field = line.split(",")[0].strip('"')
    start_str = first_field.split(" - ")[0]
    local_dt = datetime.strptime(start_str, "%d/%m/%Y %H:%M:%S").replace(tzinfo=AMS)
    return local_dt.astimezone(UTC)


def ensure_latest_data() -> None:
    # download latest data if needed (based on latest known timestamps in data files)
    now = datetime.now(UTC)
    latest_prod = latest_production_time_utc()
    latest_price = latest_price_time_utc()

    prod_from = latest_prod + timedelta(hours=1)
    price_from = latest_price + timedelta(hours=1)

    preproc_dir = DATA_DIR / "PREPROCESSED_DATA"
    has_preproc_forecast_daily = any(preproc_dir.glob("forecast_prod_data_daily_*.csv"))

    if prod_from < now - timedelta(hours=2):
        if has_preproc_forecast_daily:
            print(
                "Preprocessed forecast production data found; skipping production download."
            )
        else:
            print("Downloading latest production data...")
            try:
                download_production_data(prod_from, now.date())
            except RuntimeError as e:
                print(
                    f"Warning: failed to download production data: {e}. Continuing with available data."
                )

    if price_from < now - timedelta(days=1): # updated and needed less frequently
        print("Downloading latest ENTSOE price data...")
        try:
            download_price_data(price_from, now.date())
        except RuntimeError as e:
            print(
                f"Warning: failed to download ENTSOE price data: {e}. Continuing with available data."
            )


# Daily models (GP / Hybrid)


def build_daily_input(config: DailyConfig) -> np.ndarray:
    # builds daily input feature vector based on the requested config, akak atm only prod suported
    ensure_latest_data()

    end_day = datetime.now(UTC).date()
    start_day = end_day - timedelta(days=1)

    start_dt = datetime(start_day.year, start_day.month, start_day.day)
    end_dt = datetime(end_day.year, end_day.month, end_day.day)

    dataset = get_production_only_dataset(start_dt, end_dt, daily=True)
    if len(dataset) == 0:
        raise RuntimeError("Daily dataset is empty. Check your mounted ./data.")

    return dataset.dataframe.values[-1]


def fit_expected_features(x: np.ndarray, expected_features: int) -> np.ndarray:
    # adjusts feature vector to match expected feature count of the model --- a pretty hacky fix ngl
    x = np.asarray(x).reshape(1, -1)

    if x.shape[1] < expected_features:
        pad = np.zeros((1, expected_features - x.shape[1]))
        before = x.shape[1]
        x = np.hstack([x, pad])
        print(
            f"[WARN] Padded feature vector from {before} to {expected_features} features"
        )

    if x.shape[1] > expected_features:
        x = x[
            :, :expected_features
        ]  # truncate, so we keep all rows and only select up to expected_features columns
        print(f"[WARN] Truncated feature vector to {expected_features} features")

    return x


def predict_gp(model_dir: Path, config: DailyConfig) -> ForecastResult:
    gp_path = require_file(model_dir / "gp.pkl", "model artifact")
    gp = pickle.loads(gp_path.read_bytes())

    x = fit_expected_features(build_daily_input(config), int(gp.n_features_in_))
    mean, std = gp.predict(x, return_std=True)
    print(f"GP daily prediction: mean={mean}, std={std}")

    # based on hardcoded 9:00am forecast time. (forecast timesteps adds 1h to first one)
    forecast_start = datetime.now(UTC).replace(hour=8, minute=0, second=0, microsecond=0)

    return ForecastResult(
        model="gp",
        generated_at=datetime.now(UTC).isoformat(),
        timestamps=forecast_timestamps(forecast_start, hours=24),
        prices_eur_mwh=[float(v) for v in np.asarray(mean).reshape(-1)],
        meta={"config": config, "std": [float(v) for v in np.asarray(std).reshape(-1)]},
    )


def predict_hybrid(model_dir: Path, config: DailyConfig) -> ForecastResult:
    print("Loading hybrid GP and SVM models...")
    gp = pickle.loads(
        require_file(model_dir / "hybrid_gp.pkl", "model artifact").read_bytes()
    )
    svm = pickle.loads(
        require_file(model_dir / "hybrid_svm.pkl", "model artifact").read_bytes()
    )

    print("Loading daily input features...")
    x = fit_expected_features(build_daily_input(config), int(gp.n_features_in_))

    mean, std = HybridModel(gp, svm).predict(x)
    
    # based on hardcoded 9:00am forecast time. (forecast timesteps adds 1h to first one)
    forecast_start = datetime.now(UTC).replace(hour=8, minute=0, second=0, microsecond=0)


    return ForecastResult(
        model="hybrid",
        generated_at=datetime.now(UTC).isoformat(),
        timestamps=forecast_timestamps(forecast_start, hours=24),
        prices_eur_mwh=[float(v) for v in np.asarray(mean).reshape(-1)],
        meta={"config": config, "std": [float(v) for v in np.asarray(std).reshape(-1)]},
    )


# LSTM model - hourly predictions
def load_lstm_checkpoint(model_dir: Path) -> dict[str, Any]:
    ckpt_path = require_file(model_dir / "lstm.pt", "model artifact")
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise TypeError("lstm.pt must be a dict checkpoint (torch.save(dict,...)).")
    return checkpoint


def build_hourly_window_for_lstm(window_size: int) -> torch.Tensor:
    """
    feature pipeline is
    - time cols
    - top weather
    - cyclical time
    - price lags
    - shift weather -24h
    """
    now_utc = datetime.now(UTC)
    end = now_utc.replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(days=120)

    dataset = get_standard_dataset(start, end, daily=False)
    dataset.apply_operation(AddTimeColumns())
    dataset.apply_operation(getTop3WeatherFeatures())
    dataset.apply_operation(AddCyclicalTimeFeatures())
    dataset.apply_operation(AddLagFeatures(columns=["price"], lags=[1, 24, 168]))

    weather_cols = [
        c
        for c in dataset.dataframe.columns
        if ("wind" in c.lower() or "solar" in c.lower() or "temp" in c.lower())
    ]
    dataset.apply_operation(ShiftFeatures(columns=weather_cols, periods=-24))

    dataset._dirty = True

    feats = dataset.tensor  # [T, F]
    if len(feats) < window_size:
        raise RuntimeError(
            f"Not enough hourly rows. Need {window_size}, got {len(feats)}."
        )

    return feats[-window_size:].float()


def predict_lstm(model_dir: Path) -> ForecastResult:
    checkpoint = load_lstm_checkpoint(model_dir)
    cfg = checkpoint.get("config", {})
    norm = checkpoint.get("norm", {})

    required_cfg = ["input_dim", "hidden_dim", "num_layers", "pred_len", "window_size"]
    missing_cfg = [k for k in required_cfg if k not in cfg]
    if missing_cfg:
        raise KeyError(f"lstm.pt missing config keys: {missing_cfg}")

    required_norm = ["fmean", "fstd", "tmean", "tstd"]
    missing_norm = [k for k in required_norm if k not in norm]
    if missing_norm:
        raise KeyError(f"lstm.pt missing norm keys: {missing_norm}")

    input_dim = int(cfg["input_dim"])
    model = LSTMModel(
        input_dim=input_dim,
        hidden_dim=int(cfg["hidden_dim"]),
        num_layers=int(cfg["num_layers"]),
        pred_len=int(cfg["pred_len"]),
        output_dim=1,
        dropout=float(cfg.get("dropout", 0.2)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    window_size = int(cfg["window_size"])
    window = build_hourly_window_for_lstm(window_size)  # [W, F]
    if window.shape[1] != input_dim:
        raise RuntimeError(
            f"LSTM input_dim mismatch. Model expects {input_dim}, data has {window.shape[1]}.\n"
            f"Fix: save feature_columns in checkpoint and rebuild features exactly."
        )

    fmean = torch.as_tensor(norm["fmean"]).float()
    fstd = torch.as_tensor(norm["fstd"]).float().clamp_min(1e-8)
    tmean = torch.as_tensor(norm["tmean"]).float()
    tstd = torch.as_tensor(norm["tstd"]).float().clamp_min(1e-8)

    x = ((window - fmean) / fstd).unsqueeze(0)  # [1, W, F]

    with torch.no_grad():
        y_norm = model(x)  # [1, pred_len]
        y = y_norm.squeeze(0) * tstd + tmean  # [pred_len]

    y_np = y.cpu().numpy().reshape(-1)
    return ForecastResult(
        model="lstm",
        generated_at=datetime.now(UTC).isoformat(),
        timestamps=forecast_timestamps(datetime.now(UTC), hours=int(len(y_np))),
        prices_eur_mwh=[float(v) for v in np.asarray(y_np).reshape(-1)],
        meta={"pred_len": int(len(y_np)), "window_size": window_size},
    )
