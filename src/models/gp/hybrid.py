import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process.kernels import (
    RBF,
    RationalQuadratic,
    ConstantKernel,
    Kernel,
    WhiteKernel
)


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


def get_gp_kernel() -> Kernel:
    return (
        ConstantKernel(1.0) * RBF(length_scale=10.0, length_scale_bounds=(1e-2, 1e7))
        + ConstantKernel(1.0)
        * RationalQuadratic(length_scale=10.0, length_scale_bounds=(1e-2, 1e7))
        + WhiteKernel(noise_level=1.0)
    )
