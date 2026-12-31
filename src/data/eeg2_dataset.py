#
# Roberto Aguero
# Created on Thu December 31 2026
# Last Modified: 2026/12/31
#

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


# ----------------------------------
# One observation per subject, image and repetition
# ----------------------------------
class EEG2Dataset(Dataset):
    def __init__(self, cfg):
        root = Path(cfg.eeg_data_root)
        self.manifest = json.loads((root / "manifest.json").read_text())
        self.image_ids = np.load(root / "train_image_ids.npy", allow_pickle=False)
        self.features = torch.from_numpy(np.load(root / "train.npy", mmap_mode="c"))
        self.activity = [np.load(root / f"{name}_train.npy", mmap_mode="r")
                         for name in self.manifest["populations"]]
        self.population_channels = [values.shape[-1] for values in self.activity]
        self.width = self.population_channels[0]
        self.repetitions = self.activity[0].shape[1]
        with np.load(root / "statistics.npz", allow_pickle=False) as store:
            self.statistics = {key: store[key] for key in store.files}

    def __len__(self):
        return len(self.image_ids) * len(self.activity) * self.repetitions

    def __getitem__(self, index):
        observation, image = divmod(index, len(self.image_ids))
        population, repetition = divmod(observation, self.repetitions)
        name = self.manifest["populations"][population]
        values = self.activity[population][image, repetition]
        values = (values - self.statistics[f"{name}_mean"]) / self.statistics[f"{name}_std"]
        return {"stimulus_features": self.features[image].float(),
                "neural_response": torch.from_numpy(values),
                "population_id": population, "image_id": str(self.image_ids[image])}
