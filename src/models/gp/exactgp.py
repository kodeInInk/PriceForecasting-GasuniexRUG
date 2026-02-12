from gpytorch.means import ConstantMean, MultitaskMean
from gpytorch.kernels import RBFKernel, ScaleKernel, MultitaskKernel
from gpytorch.likelihoods import MultitaskGaussianLikelihood
from gpytorch.distributions import MultivariateNormal, MultitaskMultivariateNormal
from gpytorch.models import ExactGP as BaseExactGP
from src.models.gp.kernels import SquareExpKernel, RationalQuadraticKernel
from torch import Tensor


# Exact GP example based on gpytorch docs
class ExactGP(BaseExactGP):
    def __init__(self, train_x: Tensor, train_y: Tensor, likelihood):
        super(BaseExactGP, self).__init__(train_x, train_y, likelihood)
        self.mean_module = ConstantMean()
        self.covar_module = ScaleKernel(RBFKernel())

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return MultivariateNormal(mean_x, covar_x)


class SpecializedExactGP(BaseExactGP):
    def __init__(self, train_x: Tensor, train_y: Tensor, num_tasks: int):
        super(SpecializedExactGP, self).__init__(
            train_x, train_y, MultitaskGaussianLikelihood(num_tasks=num_tasks)
        )
        self.mean_module = MultitaskMean(ConstantMean(), num_tasks=num_tasks)
        # self.covar_module = MultitaskKernel(ScaleKernel(
        #     SquareExpKernel() +
        #     RationalQuadraticKernel()
        # ), num_tasks=num_tasks)
        self.covar_module = MultitaskKernel(RBFKernel(), num_tasks=num_tasks, rank=1)

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return MultitaskMultivariateNormal(mean_x, covar_x)
