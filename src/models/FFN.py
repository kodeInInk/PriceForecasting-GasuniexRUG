from torch import nn
from torch import Tensor


class FFN(nn.Module):
    def __init__(
        self, input_size: int, hidden_size: int, output_size: int, num_layers: int = 2
    ):
        """
        Constructor for Basic FFN

        Args:
            input_size (int): size of the input vector
            hidden_size (int): size of the hidden layers
            output_size (int): size of the output vector
            num_layers (int, optional): amount of hidden layers. Defaults to 2.
        """
        super(FFN, self).__init__()

        # Input layer, hidden layers, output layer
        layers = [nn.Linear(input_size, hidden_size), nn.ReLU()]
        for _ in range(num_layers):
            layers += [nn.Linear(hidden_size, hidden_size), nn.ReLU()]
        layers.append(nn.Linear(hidden_size, output_size))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: Tensor):
        """
        Performs a forward pass through the feedforward neural network.
        Args:
            x (torch.Tensor): Input tensor to the network.
        Returns:
            torch.Tensor: Output tensor after passing through the network layers.
        """

        x = self.layers.forward(x)
        return x
