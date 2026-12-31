#
# Roberto Aguero
# Created on Mon October 28 2026
# Last Modified: 2026/10/28
#

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


# ----------------------------------
# Anatomical channels and stimulus identities
# ----------------------------------
REGION_CHANNELS = {
    "N": {"V1": (0, 512), "V4": (512, 768), "IT": (768, 1024)},
    "F": {"V1": (0, 512), "V4": (832, 1024), "IT": (512, 832)},
}


def region_indices(monkey, region):
    return np.concatenate([np.arange(*REGION_CHANNELS[monkey][name])
                           for name in region.split("_")])


def read_paths(path, split):
    with h5py.File(path, "r") as source:
        refs = source[f"{split}_imgs/things_path"][:].reshape(-1)
        return ["".join(chr(int(c)) for c in source[ref][:].reshape(-1))
                .rstrip("\x00").replace("\\", "/") for ref in refs]


# ----------------------------------
# Match the reference split and fit training statistics
# ----------------------------------
def official_splits(train_ids, test_ids):
    """Hold out the same 10% of development images for both monkeys (seed 0)."""
    ranked = sorted(range(len(train_ids)), key=lambda i:
                    hashlib.sha256(f"0:{train_ids[i]}".encode()).digest())
    split = np.array(["train"] * len(train_ids) + ["test"] * len(test_ids))
    split[ranked[:round(0.1 * len(train_ids))]] = "val"
    return split


def prepare_store(raw, reference_path, features_dir, output, monkey, region="ALL"):
    if monkey not in ("N", "F"):
        raise ValueError("Monkey must be N or F")
    channel_indices = np.arange(1024) if region == "ALL" else np.sort(region_indices(monkey, region))
    window = {"V1": [25, 125], "V4": [50, 150], "IT": [75, 175]}.get(region, "Region-specific")
    if output.exists():
        raise FileExistsError(f"Store already exists: {output}")

    train_ids = read_paths(raw / "_logs" / "things_imgs.mat", "train")
    test_ids = read_paths(raw / "_logs" / "things_imgs.mat", "test")
    source_ids = train_ids + test_ids
    if reference_path is None:
        image_ids = np.asarray(source_ids)
        splits = official_splits(train_ids, test_ids)
    else:
        with np.load(reference_path, allow_pickle=False) as reference:
            image_ids = reference["image_id"].copy()
            splits = reference["split"].copy()
    if len(set(source_ids)) != len(source_ids) or set(source_ids) != set(image_ids):
        raise ValueError("Raw image identities do not match the existing IT store")
    lookup = {name: i for i, name in enumerate(source_ids)}
    rows = np.asarray([lookup[str(name)] for name in image_ids])
    if not np.array_equal(splits == "test", rows >= len(train_ids)):
        raise ValueError("Existing splits do not preserve the official test set")

    if features_dir is not None:
        # Match the loader's feature identity, split, and monkey-N row-index checks.
        lookup = {str(name): i for i, name in enumerate(image_ids)}
        for split in ("train", "val", "test"):
            with np.load(features_dir / f"{split}.npz", allow_pickle=False) as features:
                feature_rows = np.asarray([lookup[str(name)] for name in features["image_id"]])
                if set(features["image_id"]) != set(image_ids[splits == split]):
                    raise ValueError(f"Cached DINO images do not match the {split} split")
                if monkey == "N" and not np.array_equal(feature_rows, features["response_index"]):
                    raise ValueError("Monkey-N row order does not match the existing DINO cache")

    # Published responses already use anatomical channel order and the
    # region's response window. Do not remap or time-average them again.
    with h5py.File(raw / "THINGS_normMUA.mat", "r") as source:
        train, test = source["train_MUA"], source["test_MUA_reps"]
        if train.shape != (len(train_ids), 1024) or test.shape[1:] != (len(test_ids), 1024):
            raise ValueError("Unexpected published TVSD response dimensions")
        train_y = np.asarray(train[:, channel_indices], dtype=np.float32)
        test_reps = np.asarray(test[:, :, channel_indices], dtype=np.float32)
    activity = np.concatenate([train_y, test_reps.mean(axis=0)])[rows]
    test_rows = rows[splits == "test"] - len(train_ids)
    test_reps = test_reps[:, test_rows]
    if not np.isfinite(activity).all() or not np.isfinite(test_reps).all():
        raise ValueError(f"Nonfinite {region} responses")
    train_values = activity[splits == "train"].astype(np.float64)
    mean, std = train_values.mean(axis=0), train_values.std(axis=0)
    std[std < 1e-6] = 1.0

    manifest = {
        "monkey": monkey, "region": region, "channels": len(channel_indices),
        "channel_id_convention": "one-based channel in published THINGS_normMUA",
        "response": "Published THINGS_normMUA; official test repetitions averaged per image",
        "response_window_ms": window,
        "normalization": "Additional per-channel mean/std fitted on training rows only",
        "reference_responses": str(reference_path) if reference_path else None,
        "split_policy": ("Reference store" if reference_path else "Official test, SHA256-ranked validation, seed 0"),
        "features_dir": str(features_dir) if features_dir else None,
        "counts": {split: int(np.sum(splits == split)) for split in ("train", "val", "test")},
    }
    output.mkdir(parents=True)
    np.savez(output / "responses.npz", activity=activity, split=splits,
             image_id=image_ids, channel_id=channel_indices + 1,
             mean=mean.astype(np.float32), std=std.astype(np.float32),
             test_repetitions=test_reps)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest