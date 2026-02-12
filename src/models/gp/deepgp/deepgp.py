from gpytorch.likelihoods import MultitaskGaussianLikelihood
from gpytorch.models.deep_gps import DeepGP as DeepGPBase
from gpytorch.distributions import MultivariateNormal
from src.models.gp.deepgp.deepgp_layer import (
    DGPHiddenLayer,
    CombinedKernelLayer,
    DependantHiddenLayer,
)
import gpytorch
import torch

LAYER_TYPES = {
    "MATERN": DGPHiddenLayer,
    "COMBINED": CombinedKernelLayer,
    "DEPENDANT": DependantHiddenLayer,
}


class DeepGP(DeepGPBase):
    def __init__(
        self, input_dim: int, hidden_layer_config: list[dict], num_tasks: int = 24
    ):
        super().__init__()

        layers = []
        input_dims = input_dim
        for layer_cfg in hidden_layer_config:
            output_dims = (
                num_tasks
                if layer_cfg["output_dims"] is None
                else layer_cfg["output_dims"]
            )
            layer_constructor = LAYER_TYPES.get(layer_cfg["type"])

            if layer_constructor is None:
                raise ValueError(
                    f"Config provided non-supported type: {layer_cfg['type']}"
                )

            layer = DGPHiddenLayer(
                input_dims=input_dims,
                output_dims=output_dims,
                num_inducing=layer_cfg.get("num_inducing", 128),
                linear_mean=layer_cfg.get("linear_mean", True),
            )
            layers.append(layer)
            input_dims = layer_cfg["output_dims"]

        self.hidden = torch.nn.ModuleList(layers)

        self.likelihood = MultitaskGaussianLikelihood(
            num_tasks=num_tasks, noise_constraint=gpytorch.constraints.GreaterThan(0.0)
        )

    def forward(self, inputs) -> MultivariateNormal:
        x = inputs

        for layer in self.hidden:
            x = layer(x)
        return x

    def predict(self, inputs) -> tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        self.likelihood.eval()
        with torch.no_grad():
            latent_pred = self.forward(inputs)
            observed_pred = self.likelihood(latent_pred)

        # Average over samples
        return observed_pred.mean.mean(0), observed_pred.variance.mean(0)

    def posterior(self, inputs) -> MultivariateNormal:
        self.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            latent_pred = self.forward(inputs)
            observed_pred = self.likelihood(latent_pred)
        return observed_pred
