#
# Roberto Aguero
# Created on Mon October 28 2026
# Last Modified: 2026/10/28
#

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

# Following Meta's suggestions
def make_dino_transform(resize_size: int = 256):
    to_tensor = v2.ToImage()
    resize = v2.Resize((resize_size, resize_size), antialias=True)
    to_float = v2.ToDtype(torch.float32, scale=True)
    normalize = v2.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    return v2.Compose([to_tensor, resize, to_float, normalize])


class TVSDDataset(Dataset):
    def __init__(self, responses_path, image_root, split=None, transform=None):
        data = np.load(responses_path, allow_pickle=False)
        all_indices = np.arange(len(data["image_id"]))
        if split is not None:
            all_indices = all_indices[data["split"] == split]

        self.image_ids = data["image_id"][all_indices]
        self.response_indices = all_indices
        self.image_root = Path(image_root)
        self.transform = (
            make_dino_transform() if transform is None else transform
        )

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = str(self.image_ids[index])
        image_path = self.image_root / image_id
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        return {
            "image": image,
            "image_id": image_id,
            "response_index": int(self.response_indices[index])
        }