import sys
from pathlib import Path

from sympy import root

sys.path.append(str(Path(__file__).parent.parent))  # Add parent directory to path

from src.features.feature import (
    get_standard_dataset,
    get_production_dataset,
    get_low_feature_dataset,
    get_forecast_production_dataset,
)
from src.data.datasets import CustomDatasetABC
from datetime import datetime, timedelta
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from typing import Callable

from copy import deepcopy
import pandas as pd
from src.utils.evaluation import phase_difference
from sklearn.metrics import root_mean_squared_error
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
from tqdm import tqdm
from pathlib import Path
import json
import pickle as pkl

from habrok.configs import CONFIGS


class HybridModel:
    def __init__(self, gp: GaussianProcessRegressor, reg: MultiOutputRegressor) -> None:
        self.gp = gp
        self.reg = reg

    def predict(self, X: np.ndarray) -> np.ndarray:
        mean, std = self.gp.predict(X, return_std=True)
        pred = self.reg.predict(X)
        return 0.5 * mean + 0.5 * pred, std

    def predict_gp(self, X: np.ndarray) -> np.ndarray:
        return self.gp.predict(X, return_std=True)

    def predict_reg(self, X: np.ndarray) -> np.ndarray:
        return self.reg.predict(X)


def train_subset(
    model: GaussianProcessRegressor,
    svm_model: MultiOutputRegressor,
    scaler: StandardScaler,
    data: CustomDatasetABC,
    start: datetime,
    end: datetime,
) -> None:
    train = deepcopy(data)
    train.filter_date_range(start, end)

    train_x = train.tensor.numpy()
    train_y = train.tensor_target.numpy()
    train_x = scaler.fit_transform(train_x)
    model.fit(train_x, train_y)

    # Train SVM model for hybrid
    svm_model.fit(train_x, train_y)


def evaluate_monthly(
    model: HybridModel,
    scaler: StandardScaler,
    data: CustomDatasetABC,
    start: datetime,
    end: datetime,
) -> pd.DataFrame:
    test = deepcopy(data)
    test.filter_date_range(start, end)

    test_y = test.tensor_target.numpy()
    test_x = test.tensor.numpy()
    test_x = scaler.transform(test_x)
    test_df = test.dataframe

    # Get group indices for each month
    month_groups = test_df.groupby(test_df.index.to_period("M")).groups

    # Evaluate each month
    results = {
        "MONTH": [],
        "STDDEV": [],
        "RMSE": [],
        "PHASE": [],
        "STDDEV_GP": [],
        "RMSE_GP": [],
        "PHASE_GP": [],
        "RMSE_REG": [],
        "PHASE_REG": [],
    }
    for month, dates in month_groups.items():
        indices = test_df.index.get_indexer(dates)
        month_x = test_x[indices]
        month_y = test_y[indices]

        pred_y, std_y = model.predict(month_x)
        pred_y_gp, std_y_gp = model.predict_gp(month_x)
        pred_y_reg = model.predict_reg(month_x)

        # Metrics
        results["MONTH"].append(
            datetime(month.year, month.month, 1)
        )  # add 1 for simplicitity
        results["STDDEV"].append(std_y.mean())
        results["STDDEV_GP"].append(std_y_gp.mean())
        results["RMSE_GP"].append(root_mean_squared_error(month_y, pred_y_gp))
        results["RMSE_REG"].append(root_mean_squared_error(month_y, pred_y_reg))
        results["RMSE"].append(root_mean_squared_error(month_y, pred_y))

        def phase_difference_wrapper(true, pred):
            return np.mean(
                [
                    phase_difference(y1, y2, method="hilbert")
                    for y1, y2 in zip(true, pred)
                ]
            )

        results["PHASE"].append(phase_difference_wrapper(month_y, pred_y))
        results["PHASE_GP"].append(phase_difference_wrapper(month_y, pred_y_gp))
        results["PHASE_REG"].append(phase_difference_wrapper(month_y, pred_y_reg))
    return pd.DataFrame(results)


def evaluate_metrics(
    model: HybridModel,
    scaler: StandardScaler,
    data: CustomDatasetABC,
    start: datetime,
    end: datetime,
) -> dict:
    test = deepcopy(data)
    test.filter_date_range(start, end)

    test_y = test.tensor_target.numpy()
    test_x = test.tensor.numpy()
    test_x = scaler.transform(test_x)

    results = {}

    # predict
    pred_y, std_y = model.predict(test_x)
    pred_y_gp, std_y_gp = model.predict_gp(test_x)
    pred_y_reg = model.predict_reg(test_x)

    # Metrics
    results["STDDEV"] = std_y.mean()
    results["STDEV_GP"] = std_y_gp.mean()
    results["RMSE_GP"] = root_mean_squared_error(test_y, pred_y_gp)
    results["RMSE_REG"] = root_mean_squared_error(test_y, pred_y_reg)
    results["RMSE"] = root_mean_squared_error(test_y, pred_y)

    def phase_difference_wrapper(true, pred):
        return np.mean(
            [phase_difference(y1, y2, method="hilbert") for y1, y2 in zip(true, pred)]
        )

    results["PHASE"] = phase_difference_wrapper(test_y, pred_y)
    results["PHASE_GP"] = phase_difference_wrapper(test_y, pred_y_gp)
    results["PHASE_REG"] = phase_difference_wrapper(test_y, pred_y_reg)
    return results


def make_plots(
    results: pd.DataFrame, output_path: Path, start: datetime, end: datetime
) -> None:
    plt.figure(figsize=(10, 6))

    plt.plot(
        results["MONTH"],
        results["RMSE"],
        label=f"RMSE {start.date()}-{end.date()}",
    )
    plt.plot(
        results["MONTH"],
        results["STDDEV"],
        label=f"STD {start.date()}-{end.date()}",
        linestyle="--",
    )
    plt.xlabel("Month")
    plt.xticks(rotation=45)
    plt.gca().xaxis.set_major_locator(mdates.MonthLocator(bymonth=np.arange(1, 13, 2)))
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.ylabel("RMSE / Predicted STD")
    plt.legend(bbox_to_anchor=(1.1, 1.05))
    plt.savefig(output_path / "RMSE_STD.png")
    plt.close("all")

    plt.plot(
        results["MONTH"],
        results["PHASE"],
        label=f"PHASE {start.date()}-{end.date()}",
    )

    plt.xlabel("Month")
    plt.xticks(rotation=45)
    plt.gca().xaxis.set_major_locator(mdates.MonthLocator(bymonth=np.arange(1, 13, 2)))
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.ylabel("PHASE")
    plt.legend(bbox_to_anchor=(1.1, 1.05))
    plt.savefig(output_path / "PHASE.png")


def gp_gridsearch(
    dataloader: Callable, path: Path, configs=CONFIGS, all_years=False
) -> None:

    # Load dataset
    dataset = dataloader(
        datetime(2021, 1, 1), datetime(2025, 10, 3)
    )  # change this back

    if all_years:
        ranges = [
            (datetime(2024, 1, 1), datetime(2024, 12, 31)),
            (datetime(2023, 1, 1), datetime(2023, 12, 31)),
            (datetime(2022, 1, 1), datetime(2022, 12, 31)),
            (datetime(2021, 1, 1), datetime(2021, 12, 31)),
        ]
    else:
        ranges = [
            (datetime(2024, 1, 1), datetime(2024, 12, 31)),
        ]

    for config in tqdm(configs, desc="Configs"):
        # Load Config
        config_name = config["name"]
        kernel = config["kernel"]

        model_dir = path / config_name.replace(" ", "_")
        model_dir.mkdir(parents=True, exist_ok=True)

        for start, end in tqdm(ranges, desc="Date Ranges"):
            # Initialize models
            gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5)
            svm = MultiOutputRegressor(
                SVR(C=100, kernel="rbf", epsilon=0.5, verbose=False), n_jobs=-1
            )
            scaler = StandardScaler()

            # Train model
            output_dir = model_dir / f"{start.year}_model"
            output_dir.mkdir(parents=True, exist_ok=True)

            train_subset(gp, svm, scaler, dataset, start, end)

            hybrid_model = HybridModel(gp, svm)

            # Evaluate model
            results = evaluate_monthly(
                hybrid_model,
                scaler,
                dataset,
                end + timedelta(days=1),
                datetime(2025, 12, 31),
            )

            metrics = evaluate_metrics(
                hybrid_model,
                scaler,
                dataset,
                end + timedelta(days=1),
                datetime(2025, 12, 31),
            )

            # Save run info
            results.to_csv(output_dir / "results.csv", index=False)
            make_plots(results, output_dir, start, end)

            params = {key: str(val) for key, val in gp.kernel_.get_params().items()}
            with open(output_dir / "kernel.json", "w") as f:
                json.dump(params, f, indent=4)

            model_info = {
                "kernel": str(gp.kernel_),
                "log_marginal_likelihood": gp.log_marginal_likelihood_value_,
                "metrics": metrics,
            }

            with open(output_dir / "model_info.json", "w") as f:
                json.dump(model_info, f, indent=4)

            with open(output_dir / "scaler.pkl", "wb") as f:
                pkl.dump(scaler, f)

            with open(output_dir / "gp_model.pkl", "wb") as f:
                pkl.dump(gp, f)

            with open(output_dir / "svm_model.pkl", "wb") as f:
                pkl.dump(svm, f)


if __name__ == "__main__":
    root_path = Path(__file__).parent.parent / Path(
        f"results/gp_gridsearch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    for loader in [
        get_standard_dataset,
        get_production_dataset,
        get_low_feature_dataset,
    ]:
        results_path = root_path / loader.__name__
        results_path.mkdir(parents=True, exist_ok=True)
        gp_gridsearch(loader, results_path, all_years=True)
