#
# Roberto Aguero
# Created on Mon October 28 2026
# Last Modified: 2026/10/28
#

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class CachedTVSDDataset(Dataset):
    def __init__(self, cfg, expected_split: str, response_paths=None, response_width=None):
        features_path = Path(cfg.features_path).with_name(f"{expected_split}.npz")
        with np.load(features_path, allow_pickle=False) as features:
            if "feature_file" in features:
                self.features = torch.from_numpy(np.load(
                    features_path.parent / str(features["feature_file"].item()),
                    mmap_mode="c", allow_pickle=False,
                ))
            else:
                self.features = torch.from_numpy(features["features"].astype(np.float32))
            self.image_ids = features["image_id"].copy()
            indices = features["response_index"].copy()

        paths = list(response_paths or [cfg.responses_path])
        population_paths = list(cfg.pretrain_responses_paths) if cfg.get("population_specific", False) else paths
        self.population_ids = [population_paths.index(str(path)) for path in paths]
        self.population_channels = []
        populations = []
        for path in paths:
            with np.load(path, allow_pickle=False) as responses:
                lookup = {str(name): i for i, name in enumerate(responses["image_id"])}
                rows = np.asarray([lookup[str(name)] for name in self.image_ids])
                if not np.all(responses["split"][rows] == expected_split):
                    raise ValueError(f"Response split does not match feature split: {path}")
                if str(path) == str(cfg.responses_path) and not np.array_equal(rows, indices):
                    raise ValueError("Cached response indices do not match image identities")
                activity = responses["activity"][rows].astype(np.float32)
                if cfg.standardize_responses:
                    mean, std = responses["mean"], responses["std"]
                    activity = ((activity - mean) / std).astype(np.float32)
                populations.append(torch.from_numpy(activity))
                self.population_channels.append(activity.shape[-1])

        width = response_width or max(population.shape[-1] for population in populations)
        if any(population.shape[-1] > width for population in populations):
            raise ValueError("Response width is smaller than a population's channel count")
        self.responses = torch.cat([
            torch.nn.functional.pad(population, (0, width - population.shape[-1]))
            for population in populations
        ])

        self.split = expected_split

    def __len__(self):
        return len(self.responses)

    def __getitem__(self, index):
        image_index = index % len(self.features)
        return {
            "stimulus_features": self.features[image_index].float(),
            "neural_response": self.responses[index],
            "image_id": str(self.image_ids[image_index]),
            "population_id": self.population_ids[index // len(self.features)],
        }