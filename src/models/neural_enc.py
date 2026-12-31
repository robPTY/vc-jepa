#
# Roberto Aguero
# Created on Mon October 28 2026
# Last Modified: 2026/10/28
#

import torch
import torch.nn as nn


class NeuralEncoder(nn.Module):
    def __init__(self, num_channels: int = 256, hidden_dim: int = 256, embedding_dim: int = 64, population_channels=None):
        super().__init__()
        self.input_width = max(population_channels) if population_channels else num_channels
        if population_channels:
            self.input_projections = nn.ModuleList([nn.Linear(width, hidden_dim) for width in population_channels])
        self.network = nn.Sequential(
            nn.Identity() if population_channels else nn.Linear(num_channels, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    @classmethod
    def from_state_dict(cls, state):
        widths = [value.shape[1] for key, value in state.items()
                  if key.startswith("input_projections.") and key.endswith(".weight")]
        output = state["network.2.weight"]
        model = cls(widths[0] if widths else state["network.0.weight"].shape[1],
                    output.shape[1], output.shape[0], population_channels=widths)
        model.load_state_dict(state)
        return model

    def forward(self, responses: torch.Tensor, population_id=None) -> torch.Tensor:
        if hasattr(self, "input_projections"):
            if population_id is None:
                raise ValueError("Population-specific encoder requires population_id")
            if isinstance(population_id, int):
                projection = self.input_projections[population_id]
                return self.network(projection(responses[..., :projection.in_features]))
            hidden = responses.new_zeros((len(responses), self.network[2].in_features))
            for index, projection in enumerate(self.input_projections):
                rows = population_id == index
                if not rows.any():
                    continue
                hidden[rows] = projection(responses[rows, :projection.in_features]).to(hidden.dtype)
            return self.network(hidden)
        width = self.input_width
        if responses.shape[-1] > width:
            raise ValueError("Response width exceeds the neural encoder input width")
        responses = nn.functional.pad(responses, (0, width - responses.shape[-1]))
        return self.network(responses)