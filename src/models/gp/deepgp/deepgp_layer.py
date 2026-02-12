import torch
from gpytorch.means import ConstantMean, LinearMean, MultitaskMean
from gpytorch.kernels import MaternKernel, ScaleKernel, RBFKernel, MultitaskKernel
from src.models.gp.kernels import SquareExpKernel, RationalQuadraticKernel
from gpytorch.variational import VariationalStrategy, CholeskyVariationalDistribution
from gpytorch.distributions import MultivariateNormal, MultitaskMultivariateNormal
from gpytorch.models.deep_gps import DeepGPLayer
import gpytorch


class DGPHiddenLayer(DeepGPLayer):
    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        num_inducing: int = 128,
        linear_mean: bool = True,
    ):
        batch_shape = torch.Size([])
        inducing_points = torch.randn(output_dims, num_inducing, input_dims)

        variational_distribution = CholeskyVariationalDistribution(
            num_inducing_points=num_inducing, batch_shape=torch.Size([output_dims])
        )

        variational_strategy = VariationalStrategy(
            self,
            inducing_points,
            variational_distribution,
            learn_inducing_locations=True,
        )

        super().__init__(variational_strategy, input_dims, output_dims)
        self.mean_module = (
            ConstantMean(batch_shape=batch_shape)
            if not linear_mean
            else LinearMean(input_dims, batch_shape=batch_shape)
        )
        self.covar_module = ScaleKernel(
            MaternKernel(nu=2.5, batch_shape=batch_shape, ard_num_dims=input_dims),
            batch_shape=batch_shape,
            ard_num_dims=None,
        )

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return MultivariateNormal(mean_x, covar_x)

    def __call__(self, x, *other_inputs, **kwargs):
        """
        Overriding __call__ isn't strictly necessary, but it lets us add concatenation based skip connections
        easily. For example, hidden_layer2(hidden_layer1_outputs, inputs) will pass the concatenation of the first
        hidden layer's outputs and the input data to hidden_layer2.
        """
        if len(other_inputs):
            if isinstance(x, MultitaskMultivariateNormal):
                x = x.rsample()

            processed_inputs = [
                inp.unsqueeze(0).expand(
                    gpytorch.settings.num_likelihood_samples.value(), *inp.shape
                )
                for inp in other_inputs
            ]

            x = torch.cat([x] + processed_inputs, dim=-1)

        return super().__call__(x, are_samples=bool(len(other_inputs)))


class CombinedKernelLayer(DGPHiddenLayer):
    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        num_inducing: int = 128,
        linear_mean: bool = True,
    ):
        super().__init__(self, input_dims, output_dims, num_inducing, linear_mean)
        batch_shape = torch.Size([])

        self.covar_module = ScaleKernel(
            SquareExpKernel(batch_shape=batch_shape, ard_num_dims=input_dims)
            + RationalQuadraticKernel(batch_shape=batch_shape, ard_num_dims=input_dims),
            batch_shape=batch_shape,
            ard_num_dims=None,
        )


class DependantHiddenLayer(DeepGPLayer):
    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        num_inducing: int = 128,
        linear_mean: bool = True,
    ):
        batch_shape = torch.Size([output_dims])
        inducing_points = torch.randn(output_dims, num_inducing, input_dims)

        variational_distribution = CholeskyVariationalDistribution(
            num_inducing_points=num_inducing, batch_shape=batch_shape
        )

        variational_strategy = VariationalStrategy(
            self,
            inducing_points,
            variational_distribution,
            learn_inducing_locations=True,
        )

        super().__init__(variational_strategy, input_dims, output_dims)
        self.mean_module = (
            MultitaskMean(ConstantMean(batch_shape=torch.Size([])), output_dims)
            if not linear_mean
            else MultitaskMean(
                LinearMean(input_dims, batch_shape=torch.Size([])), output_dims
            )
        )
        self.covar_module = ScaleKernel(
            MultitaskKernel(
                MaternKernel(
                    nu=2.5, batch_shape=torch.Size([]), ard_num_dims=input_dims
                ),
                num_tasks=output_dims,
                rank=1,
            ),
            batch_shape=batch_shape,
        )

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return MultitaskMultivariateNormal(mean_x, covar_x)

    def __call__(self, x, *other_inputs, **kwargs):
        if len(other_inputs):
            if isinstance(x, MultitaskMultivariateNormal):
                x = x.rsample()

            processed_inputs = [
                inp.unsqueeze(0).expand(
                    gpytorch.settings.num_likelihood_samples.value(), *inp.shape
                )
                for inp in other_inputs
            ]

            x = torch.cat([x] + processed_inputs, dim=-1)

        return super().__call__(x, are_samples=bool(len(other_inputs)))
