import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    def __init__(
        self, input_dim, hidden_dim, num_layers, pred_len, output_dim=1, dropout=0.2
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,  # pytorch rule
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, pred_len * output_dim)

        self.pred_len = pred_len
        self.output_dim = output_dim

    def forward(self, x, mc_dropout=False):
        if mc_dropout:
            self.train()

        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        last_hidden = self.dropout(last_hidden)

        y = self.fc(last_hidden)

        y = y.view(-1, self.pred_len, self.output_dim)

        if self.output_dim == 1:
            return y.squeeze(-1)

        return y
