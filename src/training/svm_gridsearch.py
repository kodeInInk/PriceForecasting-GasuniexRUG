import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))  # Add parent directory to path


from src.features.feature import (
    get_standard_dataset,
    get_production_dataset,
    get_low_feature_dataset,
    get_forecast_production_dataset,
)
from datetime import datetime
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from typing import Callable

import pandas as pd
from sklearn.model_selection import GridSearchCV, ParameterGrid
from pathlib import Path
import json
import pickle as pkl


def svm_gridsearch(loader: Callable, results_path: Path) -> None:
    data = loader(datetime(2024, 1, 1), datetime(2025, 1, 2))
    scaler = StandardScaler()
    svm_model = MultiOutputRegressor(SVR(kernel="rbf", C=100, gamma=0.1, epsilon=0.1))

    param_grid = {
        "C": [0.1, 1, 10, 100],
        "epsilon": [0.001, 0.01, 0.1],
        "gamma": ["scale", "auto"],
        "kernel": ["rbf"],
    }
    param_grid_mor = {
        "estimator": [SVR(**params) for params in ParameterGrid(param_grid)]
    }

    # Grid search with k-fold cross-validation
    print(
        f"Starting SVM Grid Search with {len(param_grid_mor['estimator'])} combinations"
    )
    grid_search = GridSearchCV(
        estimator=svm_model,
        param_grid=param_grid_mor,
        cv=5,
        scoring="neg_mean_squared_error",
    )
    grid_search.fit(
        scaler.fit_transform(data.tensor.numpy()), data.tensor_target.numpy()
    )

    best_estimator = grid_search.best_params_["estimator"]
    best_score = -grid_search.best_score_

    out_path = results_path / "svm_gridsearch_results.json"
    with open(out_path, "w") as f:
        json.dump(
            {"best_params": best_estimator.get_params(), "best_score": best_score},
            f,
            indent=4,
        )

    svm_model.set_params(**{"estimator": best_estimator})
    svm_model.fit(scaler.transform(data.tensor.numpy()), data.tensor_target.numpy())
    model_path = results_path / "svm_model.pkl"
    with open(model_path, "wb") as f:
        pkl.dump(svm_model, f)


if __name__ == "__main__":
    root_path = Path(__file__).parent.parent / Path(
        f"results/svm_gridsearch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    for loader in [get_production_dataset]:
        results_path = root_path / loader.__name__
        results_path.mkdir(parents=True, exist_ok=True)
        svm_gridsearch(loader, results_path)
