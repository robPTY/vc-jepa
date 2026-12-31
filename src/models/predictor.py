#
# Roberto Aguero
# Created on Mon October 28 2026
# Last Modified: 2026/10/28
#

import torch
from torch import nn

class ViTPredictor(nn.Module):
    def __init__(self, input_dim, num_patches, hidden_dim=256, embedding_dim=32, 
                 num_layers=2, num_heads=4, dropout=0.1, include_global_token=False):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.cls_token = nn.Parameter(torch.empty(1, 1, hidden_dim))
        self.positions = nn.Parameter(torch.empty(1, 1 + num_patches + int(include_global_token), hidden_dim))
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                hidden_dim, num_heads, dim_feedforward=hidden_dim * 4,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            ) for _ in range(num_layers)
        ])
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, embedding_dim)
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.positions, std=0.02)

    def forward_tokens(self, stimulus_features):
        tokens = self.input_projection(stimulus_features)
        cls = self.cls_token.expand(stimulus_features.shape[0], -1, -1)
        tokens = self.input_norm(torch.cat((cls, tokens), dim=1) + self.positions)
        for block in self.blocks:
            tokens = block(tokens)
        return self.output_norm(tokens)

    def forward(self, stimulus_features):
        return self.output_projection(self.forward_tokens(stimulus_features)[:, 0])


# ----------------------------------
# Learned queries over DINO tokens
# ----------------------------------
class TransformerPredictor(nn.Module):
    def __init__(self, input_dim, num_patches, hidden_dim=256, embedding_dim=32,
                 num_queries=4, num_layers=2, num_heads=4, dropout=0.1,
                 include_global_token=False):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        # The global token has its own learned slot; the remaining slots identify patch positions.
        self.positions = nn.Parameter(torch.empty(1, num_patches + int(include_global_token), hidden_dim))
        self.queries = nn.Parameter(torch.empty(1, num_queries, hidden_dim))
        self.memory_norm = nn.LayerNorm(hidden_dim)
        self.blocks = nn.ModuleList([
            nn.TransformerDecoderLayer(
                hidden_dim, num_heads, dim_feedforward=hidden_dim * 4,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            ) for _ in range(num_layers)
        ])
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_projection = nn.Linear(num_queries * hidden_dim, embedding_dim)
        nn.init.normal_(self.positions, std=0.02)
        nn.init.normal_(self.queries, std=0.02)

    def forward(self, stimulus_features):
        """Map (batch, tokens, feature width) to unnormalized neural embeddings."""
        memory = self.memory_norm(self.input_projection(stimulus_features) + self.positions)
        queries = self.queries.expand(stimulus_features.shape[0], -1, -1)
        for block in self.blocks:
            queries = block(queries, memory)
        return self.output_projection(self.output_norm(queries).flatten(1))


# ----------------------------------
# Shared predictor construction for training and evaluation
# ----------------------------------
def build_predictor(cfg):
    if cfg["predictor_type"] == "transformer":
        return TransformerPredictor(**cfg["transformer_config"])
    return ViTPredictor(**cfg["vit_config"])