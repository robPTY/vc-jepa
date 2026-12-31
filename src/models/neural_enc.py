#
# Roberto Aguero
# Created on Mon October 28 2026
# Last Modified: 2026/10/28
#

import torch
import torch.nn as nn


# ----------------------------------
# Shared temporal and subject-specific spatial EEG filters
# ----------------------------------
class EEG2CNN(nn.Module):
    """Shared temporal filters and two subject-specific spatial filters per band."""
    def __init__(self, subjects, bands, embedding_dim):
        super().__init__()
        width = 2 * bands
        self.temporal = nn.Sequential(
            nn.Conv2d(1, bands, (1, 25), padding=(0, 12), bias=False),
            nn.BatchNorm2d(bands),
        )
        self.spatial = nn.Parameter(torch.randn(subjects, bands, 2, 63) / 63 ** 0.5)
        self.features = nn.Sequential(
            nn.BatchNorm1d(width), nn.ELU(), nn.AvgPool1d(4), nn.Dropout(0.25),
            nn.Conv1d(width, width, 9, padding=4, groups=width, bias=False),
            nn.Conv1d(width, width, 1, bias=False),
            nn.BatchNorm1d(width), nn.ELU(), nn.AdaptiveAvgPool1d(5), nn.Dropout(0.25),
        )
        self.output = nn.Linear(width * 5, embedding_dim)

    def forward(self, responses, population_id):
        x = self.temporal(responses.reshape(len(responses), 1, 63, -1))
        weights = self.spatial[population_id]
        x = torch.einsum("...fdc,...fct->...fdt", weights, x)
        return self.output(self.features(x.flatten(1, 2)).flatten(1))


# ----------------------------------
# Population-specific response projections
# ----------------------------------
class NeuralEncoder(nn.Module):
    def __init__(self, num_channels: int = 256, hidden_dim: int = 256, embedding_dim: int = 64,
                 population_channels=None, architecture="mlp"):
        super().__init__()
        self.input_width = max(population_channels) if population_channels else num_channels
        if architecture == "cnn":
            self.cnn = EEG2CNN(len(population_channels), hidden_dim, embedding_dim)
            return
        if population_channels:
            self.input_projections = nn.ModuleList([nn.Linear(width, hidden_dim) for width in population_channels])
        self.network = nn.Sequential(
            nn.Identity() if population_channels else nn.Linear(num_channels, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    @classmethod
    def from_state_dict(cls, state):
        if "cnn.spatial" in state:
            subjects, bands = state["cnn.spatial"].shape[:2]
            model = cls(hidden_dim=bands, embedding_dim=state["cnn.output.weight"].shape[0],
                        population_channels=[63] * subjects, architecture="cnn")
            model.load_state_dict(state)
            return model
        widths = [value.shape[1] for key, value in state.items()
                  if key.startswith("input_projections.") and key.endswith(".weight")]
        output = state["network.2.weight"]
        model = cls(widths[0] if widths else state["network.0.weight"].shape[1],
                    output.shape[1], output.shape[0], population_channels=widths)
        model.load_state_dict(state)
        return model

    def forward(self, responses: torch.Tensor, population_id=None) -> torch.Tensor:
        if hasattr(self, "cnn"):
            return self.cnn(responses, population_id)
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
