#
# Roberto Aguero
# Created on Mon October 28 2026
# Last Modified: 2026/10/28
#

import torch
import torch.nn as nn


class DecoderHead(nn.Module):
    def __init__(self, num_channels: int, embedding_dim: int = 16, hidden_dim: int = 128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_channels),
        )

    def forward(self, neural_embeddings: torch.Tensor) -> torch.Tensor:
        return self.network(neural_embeddings)


# ----------------------------------
# Response readout
# ----------------------------------
class LinearDecoder(nn.Module):
    def __init__(self, num_channels: int, embedding_dim: int):
        super().__init__()
        self.register_buffer("embedding_mean", torch.zeros(embedding_dim))
        self.register_buffer("embedding_std", torch.ones(embedding_dim))
        self.linear = nn.Linear(embedding_dim, num_channels)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.linear((embeddings - self.embedding_mean) / self.embedding_std)

    @torch.no_grad()
    def fit(self, embeddings: torch.Tensor, responses: torch.Tensor, alpha: float):
        """Minimize ||X W + b - Y||_F^2 / n + alpha * ||W||_F^2.

        X uses training-only coordinate standardization; the intercept is
        unpenalized. Solve in float64, then store weights in the model's dtype.
        """
        if alpha <= 0:
            raise ValueError("Ridge alpha must be positive")
        x, y = embeddings.double(), responses.double()
        mean, std = x.mean(0), x.std(0, correction=0)
        std = torch.where(std < 1e-6, torch.ones_like(std), std)
        x = (x - mean) / std
        bias = y.mean(0)
        gram = x.T @ x / len(x)
        penalty = alpha * torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
        weights = torch.linalg.solve(gram + penalty, x.T @ (y - bias) / len(x))
        self.embedding_mean.copy_(mean)
        self.embedding_std.copy_(std)
        self.linear.weight.copy_(weights.T)
        self.linear.bias.copy_(bias)
        return self


# ----------------------------------
# Response readout
# ----------------------------------
class TransformerResponseDecoder(nn.Module):
    def __init__(self, num_channels, input_dim=256, hidden_dim=128,
                 num_layers=1, num_heads=4, dropout=0.1):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.memory_norm = nn.LayerNorm(hidden_dim)
        self.queries = nn.Parameter(torch.empty(1, num_channels, hidden_dim))
        self.blocks = nn.ModuleList([
            nn.TransformerDecoderLayer(
                hidden_dim, num_heads, dim_feedforward=hidden_dim * 4,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            ) for _ in range(num_layers)
        ])
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, 1)
        nn.init.normal_(self.queries, std=0.02)

    def forward(self, tokens):
        memory = self.memory_norm(self.input_projection(tokens))
        queries = self.queries.expand(tokens.shape[0], -1, -1)
        for block in self.blocks:
            queries = block(queries, memory)
        return self.output_projection(self.output_norm(queries)).squeeze(-1)