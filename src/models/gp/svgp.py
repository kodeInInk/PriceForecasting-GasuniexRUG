import gpytorch
import torch
from src.utils.misc import get_device


# SVGP based on gpytorch docs example
class SparseVariationalGP(gpytorch.models.ApproximateGP):
    def __init__(self, inducing_points=None, output_dim=None):
        if output_dim is None:
            batch_shape = torch.Size([])
        else:
            batch_shape = torch.Size([output_dim])

        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(
            inducing_points.size(0), batch_shape=batch_shape, device=get_device()
        )

        if output_dim is None:
            variational_strategy = gpytorch.variational.VariationalStrategy(
                self,
                inducing_points,
                variational_distribution,
                learn_inducing_locations=True,
            )
        else:
            variational_strategy = gpytorch.variational.LMCVariationalStrategy(  # Should probably be changed to LMC
                gpytorch.variational.VariationalStrategy(
                    self,
                    inducing_points,
                    variational_distribution,
                    learn_inducing_locations=True,
                ),
                num_tasks=output_dim,
                num_latents=output_dim,
            )
        super(SparseVariationalGP, self).__init__(variational_strategy)

        self.mean_module = gpytorch.means.ConstantMean(
            batch_shape=batch_shape, device=get_device()
        )
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(batch_shape=batch_shape),
            batch_shape=batch_shape,
            device=get_device(),
        )
        self.likelihood = (
            gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=output_dim)
            if output_dim is not None
            else gpytorch.likelihoods.GaussianLikelihood()
        )

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)
