# Contains specialized Kernels for our task from Das et al.

from gpytorch.kernels import Kernel
import torch


class SquareExpKernel(Kernel):
    # TODO: Can consider adding possibility for priors and constraints on parameters, not used for now.
    def __init__(
        self,
        ard_num_dims=None,
        batch_shape=None,
        active_dims=None,
        lengthscale_prior=None,
        lengthscale_constraint=None,
        eps=0.000001,
        **kwargs,
    ):
        super().__init__(
            ard_num_dims,
            batch_shape,
            active_dims,
            lengthscale_prior,
            lengthscale_constraint,
            eps,
            **kwargs,
        )

        self.register_parameter(
            name="scale_length",
            parameter=torch.nn.Parameter(torch.ones(*self.batch_shape, 1, 1)),
        )

        self.register_parameter(
            name="variance",
            parameter=torch.nn.Parameter(torch.zeros(*self.batch_shape, 1, 1)),
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, **params) -> torch.Tensor:
        diff = x1 - x2
        diff_sq = diff**2
        return self.variance * torch.exp(-0.5 * diff_sq / self.scale_length**2)


class RationalQuadraticKernel(Kernel):
    def __init__(
        self,
        ard_num_dims=None,
        batch_shape=None,
        active_dims=None,
        lengthscale_prior=None,
        lengthscale_constraint=None,
        eps=0.000001,
        **kwargs,
    ):
        super().__init__(
            ard_num_dims,
            batch_shape,
            active_dims,
            lengthscale_prior,
            lengthscale_constraint,
            eps,
            **kwargs,
        )

        self.register_parameter(
            name="scale_length",
            parameter=torch.nn.Parameter(
                torch.ones(*self.batch_shape, 1, 1)
            ),  # set to ones to avoid / 0
        )

        self.register_parameter(
            name="variance",
            parameter=torch.nn.Parameter(torch.zeros(*self.batch_shape, 1, 1)),
        )

        self.register_parameter(
            name="decay",
            parameter=torch.nn.Parameter(
                torch.ones(*self.batch_shape, 1, 1)
            ),  # set to ones to avoid / 0
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, **params) -> torch.Tensor:
        diff = x1 - x2
        diff_sq = diff**2
        return (
            self.variance
            * (1 + 0.5 * diff_sq / self.decay * self.scale_length**2) ** -self.decay
        )
