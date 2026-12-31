#
# Roberto Aguero
# Created on Mon October 28 2026
# Last Modified: 2026/10/28
#

import torch
import torch.nn as nn


class StimulusEncoder(nn.Module):
    def __init__(self, weights_path):
        super().__init__()
        self.backbone = torch.hub.load(
            "/opt/dinov3",
            "dinov3_vitb16",
            source="local",
            weights=weights_path,
        )

        # Freeze DINOv3
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def forward(self, x):
        return self.backbone(x)